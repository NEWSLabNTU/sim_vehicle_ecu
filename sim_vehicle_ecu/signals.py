"""What crosses the onboard computers' boundary: the by-wire request in, the car's own sensor
readings in, the actuation out. Pure.

Every per-wheel tuple is in one order: front left, front right, rear left, rear right.
"""
import math
from typing import NamedTuple

FRONT_LEFT, FRONT_RIGHT, REAR_LEFT, REAR_RIGHT = range(4)
IS_FRONT = (True, True, False, False)

# Autoware's GearCommand / GearReport values, which the by-wire request carries
GEAR_NEUTRAL, GEAR_DRIVE, GEAR_REVERSE, GEAR_PARK = 1, 2, 20, 22


class Request(NamedTuple):
    """The by-wire request: what the vehicle interface asks of the car."""

    acceleration: float = 0.0  # m/s^2, along the gear's direction
    velocity: float = 0.0  # m/s, the planner's target (0: stopping, so a standing car holds)
    tire_angle: float = 0.0  # bicycle tire angle, rad, + left
    gear: int = GEAR_DRIVE


class Sensors(NamedTuple):
    """What the car's own sensors read: the four wheel speed sensors and the brake module's
    yaw-rate and acceleration sensor. Body frame: x forward, y left, z up.

    One sensor may be missing (scensim #198, a sensor fault): a wheel speed of None, or the
    yaw-rate and acceleration sensor's three readings None together. The estimator then leaves
    it out (`sim_vehicle_ecu.estimator.Estimator.step`)."""

    wheel_speeds: tuple = (0.0,) * 4  # rad/s, + rolling forward
    yaw_rate: float = 0.0  # rad/s, + turning left
    accel_x: float = 0.0  # m/s^2
    accel_y: float = 0.0  # m/s^2, + to the left
    # the ground truth a control component declared (sim_vehicle_ecu.component.TRUTH_INPUTS),
    # as the host delivers it (latency, noise); None for every other component
    truth: object = None


class Actuation(NamedTuple):
    """What the onboard computers and their actuators put on the wheels."""

    drive: tuple  # N m per wheel, signed along x
    brake: tuple  # N m per wheel, a magnitude (it opposes the wheel's spin)
    tire_angle: float  # the steering actuator's bicycle tire angle, rad
    # what the real controller reports (a VESC: erpm, duty, current_motor, ...), in its own
    # units, for the vehicle interface to publish and the run to record; None: nothing
    telemetry: object = None



class _ActuatorFaults(NamedTuple):
    drive_factor: float = 1.0
    drive_hold: bool = False
    brake_factor: tuple = (1.0,) * 4
    steer_hold: bool = False
    steer_rate_factor: float = 1.0


class ActuatorFaults(_ActuatorFaults):
    """The actuator faults in force this step (scensim #196; scensim's
    docs/design/actuator-faults.md), each where its actuator is modelled:

    - `drive_factor` in [0, 1]: the share of its torque the drive unit delivers, drive and regen
      (`drive_loss`; 1: none);
    - `drive_hold`: the drive request holds the acceleration it had at the first step the hold is
      on, until the first step it is off (`drive_stuck`, a stuck accelerator); the brakes follow
      the live request;
    - `brake_factor`, per wheel in [0, 1]: the share of its friction brake torque the wheel gets
      (`brake_loss`; an axle circuit is both its wheels; 1: none);
    - `steer_hold`: the tire angle holds its value at onset (`steer_stuck`);
    - `steer_rate_factor` in (0, 1]: the steering's rate limit scaled (`steer_assist_loss`).

    The default is no fault. A value out of range, not finite or of the wrong type is refused
    with a ValueError naming the field."""

    __slots__ = ()

    def __new__(cls, drive_factor=1.0, drive_hold=False, brake_factor=(1.0,) * 4,
                steer_hold=False, steer_rate_factor=1.0):
        drive_factor = _factor("drive_factor", drive_factor, 0.0)
        try:
            brake = tuple(brake_factor)
        except TypeError:
            raise ValueError(f"brake_factor {brake_factor!r}: four factors (FL FR RL RR), "
                             "not a sequence") from None
        if len(brake) != 4:
            raise ValueError(f"brake_factor {brake_factor!r}: four factors (FL FR RL RR), "
                             f"not {len(brake)}")
        brake = tuple(_factor("brake_factor", b, 0.0) for b in brake)
        steer_rate_factor = _factor("steer_rate_factor", steer_rate_factor, None)
        for name, v in (("drive_hold", drive_hold), ("steer_hold", steer_hold)):
            if not isinstance(v, bool):
                raise ValueError(f"{name} {v!r}: a bool")
        return super().__new__(cls, drive_factor, drive_hold, brake, steer_hold,
                               steer_rate_factor)

    @property
    def brake_loss(self):
        return any(b < 1.0 for b in self.brake_factor)

    @property
    def drive_loss(self):
        return self.drive_factor < 1.0

    @property
    def steer_fault(self):
        return self.steer_hold or self.steer_rate_factor < 1.0


def _factor(name, v, low):
    """`v` as a float in [low, 1] (low None: (0, 1]), or a ValueError naming the field."""
    if isinstance(v, (bool, str, bytes)):
        raise ValueError(f"{name} {v!r}: a number")
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} {v!r}: a number") from None
    ok = math.isfinite(v) and v <= 1.0 and (v > 0.0 if low is None else v >= low)
    if not ok:
        raise ValueError(f"{name} {v!r}: in {'(0' if low is None else '[0'}, 1]")
    return v


NO_FAULTS = ActuatorFaults()

# A VESC's motor command modes, as its driver's command topics name them (vesc_driver:
# commands/motor/<topic>): the value's unit is ERPM, duty (-1 to 1), A, A and rad.
MOTOR_MODES = ("speed", "duty", "current", "brake", "position")


class AckermannCommand(NamedTuple):
    """The last ``ackermann_msgs/AckermannDrive`` the vehicle interface received (the
    ``ackermann`` commands, scensim roadmap 091): the message's own semantics, kept as they are.
    A 0 ``acceleration`` or ``steering_angle_velocity`` means "as fast as possible"."""

    speed: float = 0.0  # m/s, the desired forward speed (negative: backwards)
    acceleration: float = 0.0  # m/s^2, a magnitude
    jerk: float = 0.0  # m/s^3, a magnitude
    steering_angle: float = 0.0  # rad, the virtual bicycle angle, + left
    steering_angle_velocity: float = 0.0  # rad/s, a magnitude
    age: float = math.inf  # s since it arrived; inf: none has


class VescCommand(NamedTuple):
    """What a VESC was last told (the ``vesc`` commands, scensim roadmap 091), after its
    driver's limits: the last motor command (the last message on any of the motor topics wins,
    as on the driver), and the servo's position. The component decides what an old command
    means (a real VESC stops after its own timeout)."""

    motor: str = None  # one of MOTOR_MODES; None: no motor command yet
    value: float = 0.0  # in that mode's unit
    servo: float = None  # 0 to 1; None: no servo command yet (the servo stays where it is)
    age: float = math.inf  # s since the motor command arrived; inf: none has
