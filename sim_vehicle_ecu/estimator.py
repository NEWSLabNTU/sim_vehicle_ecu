"""What the brake module estimates from its own sensors: the car's speed, each wheel's slip,
the sideslip and the road's friction. Pure.

A brake module has no speed-over-ground sensor, no slip sensor and no friction sensor; it has
four wheel speeds, a yaw rate and two accelerations, and works the rest out (van Zanten,
"Bosch ESP Systems: 5 Years of Experience", SAE 2000-01-1633; Rajamani, *Vehicle Dynamics
and Control*, ch. 8 and 14). This one does it the textbook way:

- **Reference speed**: predicted from the longitudinal acceleration, then pulled toward what
  the wheels say: all four when the car is rolling freely, the undriven ones under drive (a
  spinning driven wheel says too much), the fastest under braking (a braked wheel says too
  little). The pull is `est_speed_gain` (1/s), and `est_speed_gain_slipping` while ABS or
  traction control works a wheel, when none of the wheels can be trusted; under ABS the
  fastest wheel is a bound from below, so the estimate rises to it at once and sinks toward
  it only at `est_speed_gain_bound`. The first reading after a reset is the wheels' mean.
- **Slip**: each wheel's road speed against the reference, over `|v| + est_slip_offset`
  (the spec's brakes.estimator.slip_offset, 4 m/s on the Model 3): the brake module's own
  definition, which the ABS and TC thresholds are tuned against, independent of the
  simulator's tyre (scensim issue 100). A `max(|v|, 4)` read up to twice that at town speeds (scensim issue
  009). In a turn each wheel's own road speed differs from the car's: the yaw rate moves the
  outer wheels faster and the inner slower, and a steered front wheel rolls along its own
  heading. So each wheel speed is held against the speed its place on the car gives (the
  yaw rate sensor, the tire angle, the sideslip), for the reference speed and the slip
  alike.
- **Sideslip**: the kinematic integral `beta' = a_y / v - r` (exact for small angles, the
  acceleration being the body's in its own frame), with a washout so a sensor's bias does
  not build up: `est_sideslip_washout` s.
- **Friction**: a car shows its road's friction only at the limit. When it is there (ABS or
  traction control working a wheel, a sideslip past half the ESC's limit, or turning less than
  the steering asks), the estimate follows the acceleration it reaches (plus
  `est_mu_margin`; under traction control alone, over the driven axle's share of the load);
  away from the limit it recovers toward the design friction at `est_mu_recover_rate` /s, and
  never below what the car is reaching. Under traction control alone only the drive's forward
  push counts (a deceleration then, a landing's or the brakes', holds the estimate), and the
  estimate stays at or under `est_mu_max` (issue 038 of scensim).
- **Rough road** (scensim #25, doc-038 step 3): a wheel the module neither drives nor brakes
  turns with the road under it, so its speed (its place on the car taken out) changes as the
  acceleration sensor says. A wheel bouncing off the ground and back does not: the mean square
  of the difference over `est_rough_tau` past `est_rough_accel`^2 makes the road rough, and the
  friction estimate is held as it is until `est_rough_release` s after the last such reading (a
  wheel flaring over a bump is not ice, nor a landing grip). Evaluated on the undriven wheels
  while the module is not braking (ABS, ESC and the brakes act through braking; traction
  control works only driven wheels); a car with every wheel driven, only while coasting.
"""
import math
from typing import NamedTuple

from .calibration import G
from .esc import bicycle_yaw_rate
from .powertrain import Wheel

# Below this speed the sideslip means nothing and is held at 0, m/s.
SIDESLIP_MIN_SPEED = 1.0
# The friction estimate's smoothing at the limit, s: the accelerations are a step's.
MU_TIME_CONSTANT = 0.1


class Estimate(NamedTuple):
    speed: float  # the reference speed, m/s along x
    wheels: tuple  # four powertrain.Wheel: the speed sensor's spin, the estimated slip
    sideslip: float  # rad, + the velocity to the left of the nose
    friction: float  # the road's friction as the car has found it


class Activity(NamedTuple):
    """What the brake module itself was doing last step: how far its wheels can be trusted."""

    braking: bool = False  # any friction brake or regen on
    driving: bool = False  # the motor pushing
    abs_active: bool = False
    tc_active: bool = False


class Estimator:
    def __init__(self, calibration, driven):
        """`driven`: per wheel, whether the motor drives it."""
        self.c = calibration
        self.driven = tuple(driven)
        self.reset()

    def reset(self):
        self.speed = 0.0
        self.started = False
        self.sideslip = 0.0
        self.friction = self.c.tire_friction
        self.at_limit = False
        self.rough_ms = 0.0  # the free wheels' mean square difference, (m/s^2)^2
        self.rough_hold = 0.0  # s the estimate stays frozen
        self.rough = False
        self.last_body = None  # each wheel's speed, its place taken out, last step
        self.out = Estimate(0.0, None, 0.0, self.friction)

    def step(self, sensors, dt, tire_angle, activity):
        """This step's `Estimate` from `sensors` (None: no reading yet, as before the first
        physics step: the speed held, no wheels)."""
        c = self.c
        if sensors is None:
            self.out = Estimate(self.speed, None, self.sideslip, self.friction)
            return self.out
        r = c.wheel_radius
        road = [w * r for w in sensors.wheel_speeds]
        place = self._places(sensors.yaw_rate, tire_angle)
        # what each wheel says of the car's speed, its place on the car taken out
        body = [(u - b) / k for u, (k, b) in zip(road, place)]
        if self.started:
            self.speed = self._speed(body, sensors.accel_x, dt, activity)
        else:  # the first reading: the wheels, as a module waking up takes them
            self.speed = sum(body) / len(body)
            self.started = True
        v = self.speed
        wheels = []
        for w, u, (k, b) in zip(sensors.wheel_speeds, road, place):
            ground = k * v + b  # the road's speed along this wheel
            wheels.append(Wheel(w, (u - ground) / (abs(ground) + c.est_slip_offset)))
        wheels = tuple(wheels)
        self._sideslip(v, sensors, dt)
        self._rough(body, sensors.accel_x, dt, activity)
        self._friction(v, sensors, dt, tire_angle, activity)
        self.out = Estimate(v, wheels, self.sideslip, self.friction)
        return self.out

    def _places(self, yaw_rate, tire_angle):
        """Per wheel (k, b): the road's speed along the wheel is k v + b for the car's speed v
        at base_link (the rear axle's centre). A wheel at (x, y) moves at (v - r y, v beta + r x)
        in the body frame; a front wheel rolls along the tire angle d, so it sees that velocity's
        part along (cos d, sin d)."""
        c = self.c
        beta = self.sideslip
        half = c.wheel_tread / 2
        out = []
        for i, y in enumerate((half, -half, half, -half)):
            if i < 2:
                cd, sd = math.cos(tire_angle), math.sin(tire_angle)
                out.append((cd + beta * sd, yaw_rate * (c.wheel_base * sd - y * cd)))
            else:
                out.append((1.0, -yaw_rate * y))
        return out

    def _speed(self, road, accel_x, dt, activity):
        c = self.c
        mean = sum(road) / len(road)
        if all(abs(u) < 0.05 for u in road) and abs(self.speed) < 0.1:
            return mean  # standing: the wheels are the truth, and the integral's bias goes
        direction = 1.0 if (self.speed or mean) >= 0 else -1.0
        if activity.braking:
            candidate = direction * max(direction * u for u in road)
        elif activity.driving:
            free = [u for u, d in zip(road, self.driven) if not d]
            candidate = (sum(free) / len(free) if free
                         else direction * min(direction * u for u in road))
        else:
            candidate = mean
        predicted = self.speed + accel_x * dt
        slipping = activity.abs_active or activity.tc_active
        k = c.est_speed_gain_slipping if slipping else c.est_speed_gain
        if slipping and activity.braking and direction * (candidate - predicted) < 0:
            # under ABS even the fastest wheel is slower than the car: a bound from below,
            # followed down only as far as the acceleration's bias needs
            k = c.est_speed_gain_bound
        elif slipping and activity.braking:
            k = c.est_speed_gain  # a wheel back up to the road: the car is at least that fast
        return predicted + (candidate - predicted) * (1 - math.exp(-k * dt))

    def _sideslip(self, v, sensors, dt):
        if abs(v) < SIDESLIP_MIN_SPEED:
            self.sideslip = 0.0
            return
        rate = sensors.accel_y / v - sensors.yaw_rate
        tau = self.c.est_sideslip_washout
        self.sideslip += rate * dt - (self.sideslip * dt / tau if tau > 0 else 0.0)

    def _rough(self, body, accel_x, dt, activity):
        c = self.c
        self.rough_hold = max(self.rough_hold - dt, 0.0)
        free = [i for i, d in enumerate(self.driven) if not d]
        if not free and not activity.driving:
            free = [0, 1, 2, 3]  # every wheel driven: only coasting leaves them free
        evaluable = bool(free) and not activity.braking
        # a speed change counts only between two steps the module left the wheels alone
        last, self.last_body = self.last_body, (body if evaluable else None)
        if last is not None and evaluable and dt > 0:
            e2 = 0.0
            for i in free:
                e = (body[i] - last[i]) / dt - accel_x
                e2 = max(e2, e * e)
            self.rough_ms += (e2 - self.rough_ms) * (dt / (c.est_rough_tau + dt))
            if self.rough_ms > c.est_rough_accel * c.est_rough_accel:
                self.rough_hold = c.est_rough_release
        self.rough = self.rough_hold > 0.0

    def _friction(self, v, sensors, dt, tire_angle, activity):
        c = self.c
        reached = math.hypot(sensors.accel_x, sensors.accel_y) / G
        self.at_limit = (activity.abs_active or activity.tc_active
                         or abs(self.sideslip) > 0.5 * c.esc_sideslip_limit
                         or self._understeer(v, sensors.yaw_rate, tire_angle))
        if self.rough:
            return  # a rough road: the wheels say nothing of the road's grip (scensim #25)
        if self.at_limit:
            if activity.tc_active and not activity.abs_active:
                # only the driven axle is at its limit: its share of the load carries `reached`.
                # Drive pushes the car forward (backward in reverse, with the speed): a
                # deceleration is the brakes', the road's or a landing's, not the drive's grip
                # (scensim issue 038: -17 m/s^2 landing read as 4.7).
                # Not pushed forward at all, the car shows nothing of its grip: hold.
                drive = sensors.accel_x if v >= 0 else -sensors.accel_x
                if drive <= 0.0:
                    return
                reached = drive / G / self._driven_load(sensors.accel_x)
            target = min(max(reached + c.est_mu_margin, c.est_mu_floor), c.est_mu_max)
            self.friction += (target - self.friction) * (1 - math.exp(-dt / MU_TIME_CONSTANT))
        else:
            self.friction = min(c.tire_friction, self.friction + c.est_mu_recover_rate * dt)
            self.friction = max(self.friction, min(reached, c.tire_friction))

    def _understeer(self, v, yaw_rate, tire_angle):
        """Turning clearly less than the steering asks, the same way: the front tires at their
        limit."""
        c = self.c
        if abs(v) < c.esc_min_speed:
            return False
        want = bicycle_yaw_rate(c, v, tire_angle)
        band = c.esc_dead_band + c.esc_dead_band_share * abs(want)
        return abs(want) > band and want * yaw_rate >= 0 and abs(yaw_rate) < abs(want) - band

    def _driven_load(self, accel_x):
        """The driven wheels' share of the car's weight at `accel_x`: the static split by the
        centre of mass, shifted toward the rear under acceleration."""
        c = self.c
        front = (c.com[0] - c.com[2] * accel_x / G) / c.wheel_base
        front = min(max(front, 0.05), 0.95)
        share = sum((front if i < 2 else 1 - front) / 2 for i, d in enumerate(self.driven) if d)
        return max(share, 0.05)
