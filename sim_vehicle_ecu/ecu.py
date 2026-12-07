"""The car's onboard computers as one unit: `Ecu.step(request, sensors, dt, faults=None) ->
Actuation`. Pure.

Each step, in the order a car's would act on one sample:

1. the power steering (EPS): the requested tire angle through the steering actuator;
2. the brake module's estimates (`estimator`): reference speed, slips, sideslip, friction,
   from the sensors and what the module was doing last step;
3. the stability control (`esc`): one wheel's brake and a motor cut, from the estimates and
   the yaw rate sensor;
4. the drive unit's controller and the brake module's longitudinal part (`powertrain`):
   motor torque and each wheel's brake, through ABS and traction control.

The host steps it every physics substep with the request the vehicle interface holds and what
the car's sensors read, and applies the actuation to the wheels. It reads nothing else, but
the actuator faults a scenario puts on it (`signals.ActuatorFaults`, scensim #196), which act
where each actuator is modelled: the steering's angle and rate limit here, the drive unit's
torque and request and each wheel's friction brake in the powertrain.
"""
from .actuators import steer
from .esc import Esc
from .estimator import Activity, Estimator
from .powertrain import Degraded, make
from .signals import NO_FAULTS, Actuation


class Ecu:
    def __init__(self, calibration, estimator=None):
        """`estimator`: the brake module's (default `Estimator`); a test may hand in another
        with the same `step(sensors, dt, tire_angle, activity)` and `reset()`."""
        self.c = calibration
        self.powertrain = make(calibration)
        self.esc = Esc(calibration)
        driven = getattr(self.powertrain, "driven", (True,) * 4)
        self.estimator = estimator or Estimator(calibration, driven)
        self.reset()

    def reset(self):
        """A new episode (a spawn, a teleport): every controller and actuator at rest."""
        self.tire_angle = 0.0
        self.held_acceleration = None  # a stuck drive request's value (scensim #196)
        self.powertrain.reset()
        self.esc.reset()
        self.estimator.reset()
        self.last = None  # the last step's Actuation
        self.debug = {}

    def step(self, request, sensors, dt, faults=None):
        """The actuation for one step of `dt` s. `sensors`: this step's `Sensors`, or None
        before the car has any reading (its first physics step). `faults`: the
        `signals.ActuatorFaults` in force this step (scensim #196), None: none."""
        c = self.c
        f = faults if faults is not None else NO_FAULTS
        # steer_stuck: the tire angle holds its value at onset; steer_assist_loss: a slower
        # actuator (the steering tracks an angle, there is no torque to lose)
        if not f.steer_hold:
            self.tire_angle = steer(self.tire_angle, request.tire_angle, dt, c.max_steer_angle,
                                    c.steer_time_constant,
                                    c.steer_rate_limit * f.steer_rate_factor)
        # drive_stuck: the drive request held at its value at the window's first step
        if f.drive_hold:
            if self.held_acceleration is None:
                self.held_acceleration = request.acceleration
        else:
            self.held_acceleration = None
        est = self.estimator.step(sensors, dt, self.tire_angle, self._activity())
        # A sensor fault (scensim #198): the degraded mode a production brake module falls back
        # to, its warning lamps on. Without the yaw-rate and acceleration sensor, ESC and
        # traction control are off, ABS works on the wheel speeds; without a wheel's speed, ABS
        # is off on that wheel (base braking there), and ESC and TC, which need every wheel, too.
        imu = sensors is not None and sensors.yaw_rate is not None
        abs_off = (tuple(w is None for w in sensors.wheel_speeds) if sensors is not None
                   else (False,) * 4)
        off = sensors is not None and (not imu or any(abs_off))
        # An actuator fault (scensim #196), by the same rule (a function is off whose actuator
        # it lacks; ours, not a real module's): a brake circuit lost turns ESC off, ABS stays
        # on the healthy channels; a drive fault turns traction control off, ESC stays (it
        # brakes); a steering fault turns nothing off.
        brake_loss, drive_loss = f.brake_loss, f.drive_loss
        drive_fault = drive_loss or f.drive_hold
        esc_off = off or brake_loss
        tc_off = off or drive_fault
        esc = self.esc.step(est.speed, sensors.yaw_rate if imu else 0.0, est.sideslip,
                            self.tire_angle, est.friction, dt, enabled=not esc_off)
        kw = {} if faults is None else {"faults": f, "held": self.held_acceleration}
        torques = self.powertrain.torques(request, est.speed, dt, est.wheels, esc,
                                          sensors.accel_x if imu else None,
                                          degraded=Degraded(tc_off, abs_off), **kw)
        self.last = Actuation(torques.drive, torques.brake, self.tire_angle)
        self.debug = {**getattr(self.powertrain, "debug", {}),
                      "esc": (tuple(round(b) for b in esc.brake), esc.motor_factor),
                      "estimate": {"speed": est.speed, "sideslip": est.sideslip,
                                   "friction": est.friction,
                                   "slip": est.wheels and tuple(w.slip for w in est.wheels)},
                      "degraded": {"esc_off": esc_off, "tc_off": tc_off, "abs_off": abs_off,
                                   "brake_loss": brake_loss, "drive_loss": drive_loss,
                                   "drive_stuck": f.drive_hold,
                                   "steer_fault": f.steer_fault}}
        return self.last

    def _activity(self):
        """What the brake module was doing last step."""
        if self.last is None:
            return Activity()
        pt = self.powertrain
        motor = getattr(pt, "motor_torque", None)
        if motor is None:  # ideal: no motor of its own, the torques are the request
            braking = any(b > self.c.brake_floor for b in self.last.brake)
            driving = any(d != 0.0 for d in self.last.drive)
        else:  # the motor's torque is along the gear's direction: < 0 is regen
            braking = any(b > self.c.brake_floor for b in self.last.brake) or motor < 0
            driving = motor > 0
        abs_ = getattr(pt, "abs", None)
        tc = getattr(pt, "tc", None)
        return Activity(braking=braking, driving=driving,
                        abs_active=bool(abs_) and any(m.active for m in abs_),
                        tc_active=tc is not None and tc.active)
