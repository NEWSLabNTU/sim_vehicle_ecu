"""The drive unit's controller (VCU) and the brake module's longitudinal part, with their
actuators: how the by-wire request becomes wheel torques. Pure.

A powertrain turns the request (acceleration, velocity, gear), the car's speed and its
wheels (spin, longitudinal slip) into a drive torque and a brake torque for every wheel. The
speed and the slips are the brake module's estimates (`sim_vehicle_ecu.estimator`), not a
simulator's: `Ecu` hands them in. The physics then applies the torques with no engine model of
its own (PhysX's "drive none").

Models (`powertrain.model` in the spec):

- `ideal`: acb's contract on CARLA. The requested acceleration is realized as the force
  `m a + F_resist(v)`, split evenly over the four wheels as drive torque, capped per wheel; a
  negative force is braking (never the motor), split between the axles by the dynamic axle
  load. A standing car with no request, or in park, holds on its hold brake. No lag, no motor
  map: the car does what is asked within its limits.
- `ev`: an electric drive unit modelled on a real one (the Tesla Model 3 RWD's, in the
  shipped spec). The same feedforward `m a + F_resist(v)` becomes a motor torque request
  through the gear reduction; the motor delivers it through its torque/power envelope (peak
  torque to base speed, then constant power, nothing past its maximum speed) and a
  first-order torque lag. Deceleration is regenerative first (the motor as a generator,
  limited by its regen torque and power cap, fading out at low speed); the friction brakes
  cover the rest, through a hydraulic dead time and a first-order pressure lag, split by the
  dynamic axle load. Regen is the brake module's to blend, as on a real EV: the driven wheels'
  braking slip cuts it (regen slip control, the modulator ABS uses, on the motor's torque) and
  the friction brakes take what it gives up, by the brake distribution; and once a slip has
  shown the driven axle's grip, regen stays within a share of it (`regen_grip_share`) until
  that is forgotten (`regen_mu_recover_rate`), so a car on ice does not brake through its
  driven axle alone. ABS releases and reapplies each wheel's brake on its longitudinal slip;
  traction control cuts motor torque when a driven wheel spins. Each driven axle's
  differential (`differential`) shares the axle torque between its wheels. No hidden speed loop: what
  the model cannot deliver, Autoware's longitudinal controller sees and corrects, as on a
  real car.
- `physx` (reserved): PhysX's own DriveStandard (engine, gears, clutch, differential), with
  the request mapped to throttle and brake through accel/brake maps as a real vehicle
  interface would.
- `fmu` (reserved): an FMI 2.0 co-simulation unit (a supplier's powertrain model), stepped
  each substep.

The reserved models raise NotImplementedError from `make`, so a spec naming them fails loudly
at load instead of driving a different car.

The road load in the feedforward (`road_load`) is the car's estimate of it, from its
calibration; the simulator applies the road's own to the body.
"""
import math
from typing import NamedTuple

from .actuators import DeadTime, lag, motor_limit
from .brake import SlipModulator
from .calibration import G
from .signals import GEAR_NEUTRAL, GEAR_PARK, GEAR_REVERSE, IS_FRONT, NO_FAULTS

MODELS = ("ideal", "physx", "ev", "fmu", "component")
DRIVE_AXLES = ("rear", "front", "all")
DIFFERENTIALS = ("open", "locked", "lsd")
# Below this speed rolling resistance ramps to zero, so a standing car is not pushed about.
ROLLING_RAMP = 0.5  # m/s
# The driven axle's friction found in a slip event follows its measure with this, s (the
# estimator's MU_TIME_CONSTANT: the wheel speeds' differences are a step's).
AXLE_MU_TIME_CONSTANT = 0.1


class Torques(NamedTuple):
    """Per wheel (FL, FR, RL, RR), N m. `drive` is signed along x; `brake` is a magnitude
    (the physics opposes the wheel's spin with it)."""

    drive: tuple
    brake: tuple


class Wheel(NamedTuple):
    """One wheel as the brake module sees it."""

    rotation_speed: float = 0.0  # rad/s, positive rolling forward: the wheel speed sensor
    slip: float = 0.0  # longitudinal slip, estimated: + faster than the road, - slower


def road_load(c, v):
    """The road load the car expects at a speed `v` (m/s along x), N, signed against `v`:
    rolling resistance (Crr m g, ramped in below ROLLING_RAMP) and aerodynamic drag
    (rho Cd A v^2 / 2)."""
    roll = c.rolling_coefficient * c.mass * G * min(1.0, abs(v) / ROLLING_RAMP)
    drag = 0.5 * c.air_density * c.drag_coefficient * c.frontal_area * v * v
    return -math.copysign(roll + drag, v) if v else 0.0


def feedforward(c, accel, speed_along):
    """The tractive force (N, along the gear's direction) that gives `accel` at
    `speed_along`: the car and its spinning wheels times the acceleration, plus the road load
    and the driveline's drag it must overcome."""
    mass = c.mass + 4 * 0.5 * c.wheel_mass  # four wheels at 0.5 m r^2: m_w / 2 each, reflected
    damping = 4 * c.wheel_damping_rate * speed_along / (c.wheel_radius ** 2)
    return mass * accel - road_load(c, speed_along) + damping


def regen_limit(c, omega, speed):
    """The most braking torque the motor may regenerate at `omega` (rad/s, motor) and road
    `speed` (m/s), N m: its regen torque limit and power cap, within the motor's envelope,
    faded linearly to 0 from `regen_fade_high` down to `regen_fade_low` m/s."""
    w = abs(omega)
    t = min(c.regen_max_torque, motor_limit(c, omega))
    if w > 0:
        t = min(t, c.regen_max_power / w)
    v = abs(speed)
    lo, hi = c.regen_fade_low, c.regen_fade_high
    if v <= lo:
        return 0.0
    if v < hi:
        t *= (v - lo) / (hi - lo)
    return t


def fade(c, speed):
    """The regen fade's factor at road `speed` (m/s): 0 at or below `regen_fade_low`, 1 at or
    above `regen_fade_high`, linear between (regen_limit's)."""
    v = abs(speed)
    lo, hi = c.regen_fade_low, c.regen_fade_high
    if v <= lo:
        return 0.0
    if v < hi:
        return (v - lo) / (hi - lo)
    return 1.0


def axle_load_share(c, front_share, accel):
    """The share of the car's weight on the axle(s) a drive of `front_share` (the front
    axle's share of the motor's torque) turns, at the longitudinal acceleration `accel` (m/s^2,
    the body's): the static split by the centre of mass, shifted forward under braking."""
    front = (c.com[0] - c.com[2] * accel / G) / c.wheel_base
    front = min(max(front, 0.05), 0.95)
    if 0.0 < front_share < 1.0:
        return 1.0
    return front if front_share >= 1.0 else 1.0 - front


class Degraded(NamedTuple):
    """The brake module's degraded mode on a sensor fault (scensim #198), as its warning lamps
    show it: traction control off (no yaw-rate and acceleration sensor, or a wheel speed
    missing), and ABS off per wheel whose speed sensor is missing (base braking there)."""

    tc_off: bool = False
    abs_off: tuple = (False,) * 4


NOT_DEGRADED = Degraded()


class Powertrain:
    """The interface: `torques(req, speed, dt, wheels=None, esc=None, accel=None,
    degraded=None, faults=None, held=None) -> Torques`.
    `speed` is the car's forward speed (m/s), `wheels` the four `Wheel`s (None: none known yet),
    `esc` the stability control's request (`sim_vehicle_ecu.esc`), which only `ev` acts on:
    `ideal` has no brake hydraulics or ABS to put it through; `accel` the acceleration sensor's
    longitudinal reading (m/s^2; None: none yet), which `ev`'s regen slip control takes the
    axle loads and a runaway wheel's deficit from; `degraded` a `Degraded` (None: none), which
    only `ev` acts on; `faults` the `signals.ActuatorFaults` in force (scensim #196; None: none)
    and `held` the acceleration a stuck drive request holds (None: not held), which each acts on
    where it models the actuator."""

    name = ""

    def __init__(self, calibration):
        self.c = calibration

    def torques(self, req, speed, dt, wheels=None, esc=None, accel=None, degraded=None,
                faults=None, held=None):  # pragma: no cover - interface
        raise NotImplementedError

    def reset(self):
        """A new episode: forget any internal state (none for `ideal`)."""


def _holding(req, speed):
    return (req.gear == GEAR_PARK
            or (abs(req.velocity) < 0.01 and req.acceleration <= 0.01 and abs(speed) < 0.1))


def _direction(req):
    return -1.0 if req.gear == GEAR_REVERSE else 1.0


class IdealPowertrain(Powertrain):
    name = "ideal"

    def torques(self, req, speed, dt, wheels=None, esc=None, accel=None, degraded=None,
                faults=None, held=None):
        t = self._torques(req, speed)
        if faults is None:
            return t
        drive = t.drive
        if held is not None and req.gear not in (GEAR_NEUTRAL, GEAR_PARK):
            # drive_stuck: the drive from the held request, the brakes from the live one
            c = self.c
            direction = _direction(req)
            push = feedforward(c, held, direction * speed)
            d = (direction * min(c.max_drive_torque, push * c.wheel_radius / 4) if push >= 0
                 else 0.0)
            drive = (d,) * 4
        return Torques(tuple(d * faults.drive_factor for d in drive),
                       tuple(b * k for b, k in zip(t.brake, faults.brake_factor)))

    def _torques(self, req, speed):
        c = self.c
        r = c.wheel_radius
        if _holding(req, speed):
            return Torques((0.0,) * 4, (c.hold_brake_torque,) * 4)
        if req.gear == GEAR_NEUTRAL:
            return Torques((0.0,) * 4, (0.0,) * 4)
        direction = _direction(req)
        # Along the gear's direction: positive pushes that way, negative slows it down.
        push = feedforward(c, req.acceleration, direction * speed)
        if push >= 0:
            return Torques((direction * min(c.max_drive_torque, push * r / 4),) * 4, (0.0,) * 4)
        # Brakes, never the motor: decelerating to a stop does not drive it backwards. Split
        # by the dynamic axle loads, so a hard stop reaches the tires' limit on all four
        # together instead of locking the unloaded rear first.
        front = c.brake_split(-req.acceleration)
        total = -push * r
        f = min(total * front / 2, c.max_brake_torque)
        b = min(total * (1 - front) / 2, c.max_brake_torque)
        return Torques((0.0,) * 4, (f, f, b, b))


class EvPowertrain(Powertrain):
    name = "ev"

    def __init__(self, calibration):
        super().__init__(calibration)
        c = calibration
        if c.drive_axle not in DRIVE_AXLES:
            raise ValueError(f"drive_axle {c.drive_axle!r}: one of {', '.join(DRIVE_AXLES)}")
        if c.diff_type not in DIFFERENTIALS:
            raise ValueError(f"diff_type {c.diff_type!r}: one of {', '.join(DIFFERENTIALS)}")
        for k in ("gear_ratio", "motor_peak_torque", "motor_peak_power", "motor_max_rpm"):
            if not getattr(c, k) > 0:
                raise ValueError(f"ev powertrain: {k} must be positive")
        self.front_share = {"rear": 0.0, "front": 1.0, "all": c.front_drive_share}[c.drive_axle]
        s = self.front_share
        # Each wheel's share of the axle torque: an open differential halves it.
        self.drive_share = (s / 2, s / 2, (1 - s) / 2, (1 - s) / 2)
        self.driven = tuple(x > 0 for x in self.drive_share)
        self.brake_delay = (DeadTime(c.brake_dead_time), DeadTime(c.brake_dead_time))
        self.abs = [SlipModulator(c.abs_slip_release, c.abs_slip_reapply,
                                  c.abs_release_rate, c.abs_apply_rate) for _ in range(4)]
        self.tc = SlipModulator(c.tc_slip_limit, c.tc_slip_reapply,
                                c.tc_release_rate, c.tc_apply_rate)
        self.rsc = SlipModulator(c.regen_slip_release, c.regen_slip_reapply,
                                 c.regen_release_rate, c.regen_apply_rate)
        self.reset()

    def reset(self):
        self.motor_torque = 0.0  # N m at the motor shaft, along the gear's direction
        self.pressure = [0.0, 0.0]  # friction brake torque per wheel, front and rear axle
        for d in self.brake_delay:
            d.reset()
        for m in self.abs:
            m.reset()
        self.tc.reset()
        self.rsc.reset()
        self.axle_mu = None  # the driven axle's friction a regen slip showed (None: not known)
        self.mu_measured = None  # its measure in this slip event, smoothed
        self.slip_event = False  # a driven wheel has slipped under regen, the modulator still on
        self.regen_capped = False  # last step's regen was held at the cap
        self.regen_excess = False  # last step's regen asked beyond the driven axle's share
        self.last_spins = None  # the driven wheels' peripheral speeds last step, m/s
        self.last_slower = None  # last step's driven-wheel deceleration past the car's, m/s^2
        self.since_spin = math.inf  # s since the driven wheels were last in a drive slip
        self.abs_event = False  # ABS has worked a wheel in this stop: no regen until it ends
        self.wind = [0.0, 0.0]  # per axle (front, rear): the coupling's held torque, N m
        self.debug = {}

    @property
    def slipping(self):
        """ABS, traction control or the regen slip control is working a wheel."""
        return self.tc.active or self.rsc.active or any(m.active for m in self.abs)

    def motor_speed(self, speed, wheels):
        """Motor shaft speed, rad/s: the driven wheels' mean spin (the car's speed when the
        wheels are not known) through the reduction."""
        if wheels:
            spins = [w.rotation_speed for w, d in zip(wheels, self.driven) if d]
            wheel = sum(spins) / len(spins)
        else:
            wheel = speed / self.c.wheel_radius
        return wheel * self.c.gear_ratio

    def torques(self, req, speed, dt, wheels=None, esc=None, accel=None, degraded=None,
                faults=None, held=None):
        """`esc`: a `sim_vehicle_ecu.esc.EscOut` of this step, its brake added to each wheel's
        ahead of ABS and its factor on the motor's torque; `accel`: the longitudinal
        acceleration sensor's reading; `faults` and `held` (scensim #196): the drive unit's
        delivered torque (drive and regen) scaled by `drive_factor`, after its lag and envelope;
        the motor's request from `held` while the drive request is stuck, the friction brakes
        then taking all the live request's braking (no regen); each wheel's friction brake
        scaled by its `brake_factor`, ahead of ABS and the torque clamp."""
        c = self.c
        degraded = degraded or NOT_DEGRADED
        faults = faults or NO_FAULTS
        r, ratio = c.wheel_radius, c.gear_ratio
        direction = _direction(req)
        omega = self.motor_speed(speed, wheels)
        hold = _holding(req, speed)
        regen_force = 0.0
        cap = None
        self.regen_slip(direction, speed, wheels, accel, hold, dt)
        self.regen_capped = self.regen_excess = False
        friction = (0.0, 0.0)  # per wheel friction torque requests, front and rear axle
        if hold or req.gear == GEAR_NEUTRAL or abs(speed) < c.abs_min_speed:
            self.abs_event = False
        if hold or req.gear == GEAR_NEUTRAL:
            request = 0.0
            if hold:
                friction = (c.hold_brake_torque, c.hold_brake_torque)
        else:
            push = feedforward(c, req.acceleration, direction * speed)
            if push >= 0:
                self.abs_event = False
                request = min(push * r / ratio, motor_limit(c, omega))
            elif held is not None:
                # a stuck drive request: the motor follows it (below), so no regen; the
                # friction brakes take the live request's braking
                brake = -push
                if any(m.active for m in self.abs):
                    self.abs_event = True
                decel = min(-req.acceleration, c.tire_friction * G)
                friction = self.split_friction(brake, 0.0, decel)
                request = 0.0
            else:
                brake = -push
                # Regeneration first, unless ABS has worked a wheel in this stop: the brake
                # controller then hands all braking to the friction brakes until the stop
                # ends (handing it back mid-stop would leave a gap the size of the
                # hydraulics' lag every time ABS lets go).
                if any(m.active for m in self.abs):
                    self.abs_event = True
                available = 0.0 if self.abs_event else regen_limit(c, omega, speed)
                regen_force = min(brake, available * ratio / r)
                # The axle split follows the deceleration the car can reach: an EBD works
                # from the measured deceleration, which the tires cap near mu g.
                decel = min(-req.acceleration, c.tire_friction * G)
                # The regen slip control, on the regen beyond the driven axle's share of the
                # brakes (below it, regen only stands in for that axle's friction brakes and
                # cutting it would not unload the axle): held within the driven axle's grip
                # once that is known, and cut while the driven wheels slip; the friction
                # brakes take the rest.
                own = self.regen_share(brake, decel)
                self.regen_excess = regen_force > own
                cap = self.regen_cap(accel)
                if cap is not None and regen_force > max(cap, own):
                    regen_force = max(cap, own)
                    self.regen_capped = True
                if regen_force > own and self.rsc.factor < 1.0:
                    regen_force = own + (regen_force - own) * self.rsc.factor
                request = -regen_force * r / ratio
                # The friction brakes lead the fade (regen_blend_lead, scensim issue 222): they
                # take regen as it will be one lead ahead at the deceleration asked, so their
                # dead time and lag hand over as the motor's lag gives it up
                split = regen_force
                lead = c.regen_blend_lead
                if lead > 0.0 and regen_force > 0.0:
                    now = fade(c, speed)
                    if now > 0.0:
                        split = regen_force * fade(c, max(0.0, abs(speed) - decel * lead)) / now
                friction = self.split_friction(brake, split, decel)
        if held is not None and req.gear not in (GEAR_NEUTRAL, GEAR_PARK):
            # drive_stuck: the motor's request from the held acceleration, drive only
            held_push = feedforward(c, held, direction * speed)
            request = (min(held_push * r / ratio, motor_limit(c, omega)) if held_push >= 0
                       else 0.0)
        # The motor: the inverter's torque lag, within the envelope at the present speed.
        limit = motor_limit(c, omega)
        self.motor_torque = lag(self.motor_torque, request, dt, c.motor_time_constant)
        self.motor_torque = max(-limit, min(limit, self.motor_torque))
        # drive_loss: the share of its torque the drive unit delivers, drive and regen
        delivered = self.motor_torque * faults.drive_factor
        if esc is not None and delivered > 0:
            delivered *= esc.motor_factor
        # Traction control: a driven wheel spinning past its slip limit cuts motor torque.
        if wheels and c.tc_enabled and delivered > 0 and not degraded.tc_off:
            spin = max(direction * w.slip for w, d in zip(wheels, self.driven) if d)
            delivered *= self.tc.step(spin, dt)
        else:
            self.tc.step(0.0, dt, enabled=False)
        axle = direction * delivered * ratio
        drive = list(axle * s for s in self.drive_share)
        transfer = [0.0, 0.0]
        if wheels:
            for k, (a, b) in enumerate(((0, 1), (2, 3))):
                if self.driven[a]:
                    transfer[k] = self.differential(drive[a] + drive[b], direction,
                                                    wheels[a].rotation_speed,
                                                    wheels[b].rotation_speed, dt, k)
                    drive[a] -= transfer[k]
                    drive[b] += transfer[k]
        drive = tuple(drive)
        # The friction brakes: dead time, then the pressure's first-order build-up, per axle. A
        # brake let off (no request) is released below the floor; a standing request below it
        # brakes (scensim #167: at walking speed, regen faded, it used to brake nothing).
        for i in range(2):
            delayed = self.brake_delay[i].step(friction[i], dt)
            self.pressure[i] = lag(self.pressure[i], delayed, dt, c.brake_time_constant)
            if self.pressure[i] < c.brake_floor and delayed <= 0.0:
                self.pressure[i] = 0.0
        # ABS per wheel on its slip against the direction of travel (regen counts as braking
        # on a driven wheel); off below abs_min_speed, where the slip means little.
        abs_on = (c.abs_enabled and wheels is not None and not hold
                  and abs(speed) > c.abs_min_speed)
        brake = []
        for i in range(4):
            pressure = self.pressure[0 if IS_FRONT[i] else 1] + (esc.brake[i] if esc else 0.0)
            pressure *= faults.brake_factor[i]  # brake_loss: what this wheel's circuit has
            lock = -direction * wheels[i].slip if wheels else 0.0
            braking = pressure > 1.0 or (self.driven[i] and self.motor_torque < 0)
            factor = self.abs[i].step(lock, dt,
                                      enabled=abs_on and braking and not degraded.abs_off[i])
            brake.append(min(pressure * factor, c.max_brake_torque))
        self.debug = {"motor_torque": self.motor_torque, "delivered": delivered,
                      "motor_limit": limit, "omega": omega, "regen_force": regen_force,
                      "friction_request": friction, "pressure": tuple(self.pressure),
                      "abs": tuple(m.factor for m in self.abs), "tc": self.tc.factor,
                      "diff_transfer": tuple(transfer), "regen_factor": self.rsc.factor,
                      "regen_cap": cap, "axle_mu": self.axle_mu}
        return Torques(drive, tuple(brake))

    def regen_slip(self, direction, speed, wheels, accel, hold, dt):
        """One step of the regen slip control's modulator and of the driven axle's friction it
        has found (`axle_mu`), from the wheels' speeds and slips and the acceleration sensor.

        The modulator works while the motor regenerates (its torque against the gear's
        direction) beyond the driven axle's share of the brakes, on the driven wheels' worst
        braking slip (a locked axle's: its two wheels' mean), as ABS works a wheel's brake: it
        releases past the release slip or when a driven wheel runs away (below), and reapplies
        within the reapply slip. From such a release until the modulator lets go is a slip
        event: the axle is at its limit, and what it carries is its grip. Between events the
        friction found is never held below what the axle carries without slipping, and is
        forgotten at `regen_mu_recover_rate` (1/s) while regen asks less than it allows, up to
        the design friction, where it is unknown again."""
        c = self.c
        on = (c.regen_slip_control and wheels is not None and not hold
              and abs(speed) > c.abs_min_speed)
        regen = self.motor_torque < 0 and self.regen_excess
        lock = 0.0
        spins = None
        if wheels:
            slips = [-direction * w.slip for w, d in zip(wheels, self.driven) if d]
            spins = [direction * w.rotation_speed * c.wheel_radius
                     for w, d in zip(wheels, self.driven) if d]
            # a spool turns its wheels at one speed, so in a turn the inner one reads a braking
            # slip and the outer a driving one: the axle's own is their mean
            if c.diff_type == "locked":
                lock, spins = sum(slips) / len(slips), [sum(spins) / len(spins)]
            else:
                lock = max(slips)
        # The driven axle's braking force as the car's deceleration shows it (the body's mass
        # times it, less the road load and the undriven axle's friction brakes), and as the
        # brakes put it on (the motor's regen and the axle's own friction brakes).
        carried = applied = None
        if accel is not None:
            fs = self.front_share
            undriven = 0.0 if 0.0 < fs < 1.0 else 2 * self.pressure[
                1 if fs >= 1.0 else 0] / c.wheel_radius
            carried = (road_load(c, direction * speed) - c.mass * direction * accel
                       - undriven)
            own = self.pressure[0] + self.pressure[1] if 0.0 < fs < 1.0 else self.pressure[
                0 if fs >= 1.0 else 1]
            applied = (-self.motor_torque * c.gear_ratio + 2 * own) / c.wheel_radius
        # A driven wheel running away, its tyre past the peak whatever the road's (ice's peaks
        # at 0.05, asphalt's at 0.25): past regen_runaway_slip, slowing faster than the car by
        # regen_runaway_decel (a Bosch ABS's wheel deceleration threshold), and the axle
        # carrying less than regen_runaway_deficit short of what the brakes put on it. Each
        # alone also fires on a grippy road: a wheel taking up a new brake torque, or coming
        # down from a wheelspin, slows as fast for a few steps, but the car then decelerates
        # with it. Released as if past the release slip.
        # A slip past the release slip starts a release only when the axle has lost its grip
        # there: short of its brakes, or its wheels still slowing faster than the car by
        # regen_slip_growth (a tyre past its peak whose force does not fall still locks if the
        # brakes ask more than it carries: a quarter of asphalt's friction, 15 % short, the
        # wheel 2 g faster). On a road whose tyre peaks late and keeps its force (wet mud's peak
        # at 0.2, sliding share 1) a driven wheel braking at 0.3 slip holds there carrying what
        # the brakes put on it (issue 011: 0.92 of it, the wheel 0.27 g faster than the car in
        # a braking drift), and cutting or holding regen only moves the braking to the other
        # axle. Once released, the slip alone, as ABS. Without an acceleration reading, the
        # slip alone.
        # The car's deceleration lags a reversal of the driven tyres' force: a wheel coming
        # down from a wheelspin into regen crosses the road's speed and slows 4-7 g faster
        # than a car still pushed by that tyre a moment ago (wet mud, issue 011: every slip
        # event there, its grip read at the floor). So neither test until the driven wheels
        # have been out of a drive slip for regen_spin_settle.
        self.since_spin = 0.0 if lock < -c.regen_slip_reapply else self.since_spin + dt
        settled = self.since_spin >= c.regen_spin_settle
        short = carried is None or (settled
                                    and carried < (1.0 - c.regen_runaway_deficit) * applied)
        runaway = growing = False
        rate = slower = None  # the driven wheels' mean peripheral acceleration, m/s^2
        if spins and self.last_spins and len(spins) == len(self.last_spins):
            rates = [(u - u0) / dt for u, u0 in zip(spins, self.last_spins)]
            rate = sum(rates) / len(rates)
            if carried is not None:
                slower = direction * accel - min(rates)  # the wheels' deceleration past the car's
                runaway = short and lock > c.regen_runaway_slip and slower > c.regen_runaway_decel
                # a wheel settling from a wheelspin slows past the car by less every step (57,
                # 38, 25, 17, 11.5 m/s^2 on the Model 3, issue 106) and is still past
                # regen_slip_growth when the settle time ends; a tyre past its peak holds or
                # gains it. So growing only while it does not fall.
                falling = self.last_slower is not None and slower < self.last_slower
                growing = settled and slower > c.regen_slip_growth and not falling
        self.last_slower = slower if rate is not None and carried is not None else None
        self.last_spins = spins
        slipped = lock > c.regen_slip_release and (short or growing or self.rsc.active)
        limit = runaway or slipped
        self.rsc.step(max(lock, c.regen_slip_release + 1e-6) if limit
                      else min(lock, c.regen_slip_release), dt, enabled=on and regen)
        if not on or accel is None:
            self.slip_event = False
            return
        weight = axle_load_share(c, self.front_share, accel) * c.mass * G
        if regen and limit and not self.slip_event:
            self.slip_event = True
            self.mu_measured = None
        if self.slip_event:
            # The axle's grip through the event: the force its tyres put on the road, from
            # the wheels' own balance (what the brakes and the driveline's drag hold them back
            # with, less what their inertia gives up as they slow: I u' / r^2), which, unlike
            # the car's deceleration, does not lag the tyre. Smoothed, and the event's highest
            # held as the axle's friction found (the first of an event replaces the last's:
            # the road may have changed), regen within its share of it at once.
            if self.motor_torque < 0 and rate is not None:
                n, r2 = sum(self.driven), c.wheel_radius ** 2
                spin = sum(spins) / len(spins)
                force = applied + n * (c.wheel_damping_rate * spin
                                       + 0.5 * c.wheel_mass * r2 * rate) / r2
                mu = max(force, 0.0) / weight
                if self.mu_measured is None:
                    self.mu_measured = self.axle_mu = max(mu, c.est_mu_floor)
                else:
                    self.mu_measured += (mu - self.mu_measured) * (
                        1 - math.exp(-dt / AXLE_MU_TIME_CONSTANT))
                    self.axle_mu = max(self.axle_mu, self.mu_measured)
            if self.rsc.active:
                return
            self.slip_event = False
        if self.axle_mu is None:
            return
        if not self.regen_capped:
            self.axle_mu += c.regen_mu_recover_rate * dt
        if regen and lock < c.regen_slip_reapply:
            self.axle_mu = max(self.axle_mu, applied / weight)
        if self.axle_mu >= c.tire_friction:
            self.axle_mu = None

    def regen_share(self, brake, decel):
        """The most regen (N at the tyres) that stays within the driven axle(s)' share of a
        braking force `brake` at `decel` by the brake distribution: regen beyond it is what
        brakes the driven axle harder than the distribution would (split_friction takes it off
        the other axle's friction)."""
        share = self.c.brake_split(decel)
        s = self.front_share
        if s >= 1.0:
            return brake * share
        if s <= 0.0:
            return brake * (1 - share)
        return min(brake * share / s, brake * (1 - share) / (1 - s))

    def regen_cap(self, accel):
        """The most regen (N at the tyres) the driven axle's friction found allows at the
        body's acceleration `accel`: `regen_grip_share` of its grip; None when not known."""
        c = self.c
        if self.axle_mu is None or accel is None:
            return None
        share = axle_load_share(c, self.front_share, accel)
        return c.regen_grip_share * self.axle_mu * share * c.mass * G

    def differential(self, axle_torque, direction, spin_left, spin_right, dt, axle=1):
        """The torque (N m) an axle's differential moves from its left wheel to its right one,
        both wheels spinning at `spin_left` and `spin_right` (rad/s) under `axle_torque` along
        the gear's `direction`; `axle` 0 front, 1 rear. A locked axle takes the torque that
        holds the two wheels at one speed; a clutch-type LSD the same, up to its preload plus
        its lock share of the axle torque (the power share under drive, the coast share on the
        overrun); an open one none.

        Holding them at one speed takes, beside the torque that brings them together within the
        step against their inertia, I (w_left - w_right) / (2 dt), the torque the tires' scrub
        pulls them apart with, which this unit does not measure. So the coupling is a stiff
        shaft: the inertia's share as its damping, and the speed difference integrated (the
        wheels' angle between them) as its spring, I / (4 dt^2) N m per rad: at dt its stiffest
        that stays damped when the tires carry nothing (both sliding). In a steady corner the
        spring winds up to the scrub torque and the wheels turn at one speed (issue 022: the
        damping alone held a tenth of a spool's slip difference). The spring holds at most the
        axle's tires' grip, and a slipping LSD's clutch holds no more than it moves."""
        c = self.c
        if c.diff_type == "open":
            return 0.0
        inertia = 0.5 * c.wheel_mass * c.wheel_radius ** 2
        gap = spin_left - spin_right
        damping = inertia * gap / (2 * dt)
        grip = c.tire_friction * c.mass * G * c.wheel_radius / 2
        want = damping + self.wind[axle]
        wind = max(-grip, min(grip, self.wind[axle] + inertia * gap / (4 * dt)))
        if c.diff_type == "lsd":
            lock = c.diff_power_lock if axle_torque * direction >= 0 else c.diff_coast_lock
            limit = c.diff_preload + lock * abs(axle_torque)
            want = max(-limit, min(limit, want))
            wind = max(-limit, min(limit, wind))
        self.wind[axle] = wind
        return want

    def split_friction(self, brake, regen, decel):
        """Per wheel friction torque (front, rear) for a total braking force `brake` (N) of
        which the motor regenerates `regen` on the driven axle(s): the dynamic axle load
        distribution of the total, with regen taking its axle's share first; regen beyond
        that share (mild braking) comes off the other axle's friction."""
        c = self.c
        share = c.brake_split(decel)
        front, rear = brake * share, brake * (1 - share)
        regen_front, regen_rear = regen * self.front_share, regen * (1 - self.front_share)
        excess = max(0.0, regen_front - front) + max(0.0, regen_rear - rear)
        front = max(0.0, front - regen_front)
        rear = max(0.0, rear - regen_rear)
        cut = min(front, excess)
        front, excess = front - cut, excess - cut
        rear -= min(rear, excess)
        return front * c.wheel_radius / 2, rear * c.wheel_radius / 2


def make(calibration):
    """The powertrain `calibration.powertrain` names."""
    name = calibration.powertrain or "ideal"
    if name == "ideal":
        return IdealPowertrain(calibration)
    if name == "ev":
        return EvPowertrain(calibration)
    if name == "component":
        raise ValueError("powertrain 'component' is the user's whole control component, not a "
                         "powertrain of Ecu: step it through sim_vehicle_ecu.component.for_spec")
    if name in MODELS:
        raise NotImplementedError(
            f"powertrain {name!r} is reserved and not implemented yet; 'ideal' and 'ev' are")
    raise ValueError(f"unknown powertrain {name!r}; known: {', '.join(MODELS)}")
