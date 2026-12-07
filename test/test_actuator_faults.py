"""scensim #196: actuator faults inside the onboard computers. `Ecu.step(..., faults=)` takes an
`ActuatorFaults` beside the sensors, and the powertrain and the steering apply it where each
actuator is modelled: the drive unit's delivered torque (drive and regen) scaled, its request
held (a stuck accelerator), a brake circuit's torque scaled per wheel, the tire angle held, the
steering's rate limit scaled. Pure."""
import math

import pytest

from sim_vehicle_ecu import Calibration, Ecu, Request, Sensors, signals
from sim_vehicle_ecu import powertrain as pt
from sim_vehicle_ecu.actuators import steer
from sim_vehicle_ecu.estimator import Estimate

DT = 1 / 60


class Given:
    """A test estimator: returns the estimate it is given (test_ecu.py's)."""

    def __init__(self, estimate):
        self.estimate = estimate

    def reset(self):
        pass

    def step(self, sensors, dt, tire_angle, activity):
        return self.estimate


def faults(**kw):
    return signals.ActuatorFaults(**kw)


def rolling_ecu(c, speed=20.0, slips=(0.0,) * 4):
    w = speed / c.wheel_radius
    est = Estimate(speed, tuple(pt.Wheel(w, s) for s in slips), 0.0, 1.0)
    return Ecu(c, estimator=Given(est)), Sensors((w,) * 4, 0.0, 0.0, 0.0)


# --- drive_loss ---------------------------------------------------------------------------------

@pytest.mark.parametrize("accel", [1.5, -1.0])   # drive, then regen
def test_drive_loss_scales_the_delivered_drive_and_regen(accel):
    c = Calibration()
    healthy, sens = rolling_ecu(c)
    faulted, _ = rolling_ecu(c)
    req = Request(acceleration=accel, velocity=20.0)
    f = faults(drive_factor=0.3)
    for _ in range(40):
        a = healthy.step(req, sens, DT)
        b = faulted.step(req, sens, DT, faults=f)
        assert b.drive == pytest.approx(tuple(0.3 * x for x in a.drive), rel=1e-12, abs=1e-12)
        assert b.brake == a.brake          # the friction brakes do not stand in for it
    assert (a.drive[2] > 100.0) if accel > 0 else (a.drive[2] < -10.0)


def test_drive_loss_on_the_ideal_powertrain_scales_its_drive():
    c = Calibration(powertrain="ideal")
    healthy, sens = rolling_ecu(c, speed=5.0)
    faulted, _ = rolling_ecu(c, speed=5.0)
    req = Request(acceleration=1.0, velocity=20.0)
    a = healthy.step(req, sens, DT)
    b = faulted.step(req, sens, DT, faults=faults(drive_factor=0.0))
    assert a.drive[0] > 0 and b.drive == (0.0,) * 4


# --- drive_stuck --------------------------------------------------------------------------------

def test_drive_stuck_holds_the_request_from_the_window_start_and_releases_at_its_end():
    """The live request: 0.5 m/s^2 before the window, 1.0 at its first step, then 0.2, then a
    stop (-2.0). Held, the motor follows 1.0 (the request at the window's first step) to its
    last step, the brakes the live stop; one step after the window it lets go."""
    c = Calibration()
    stuck, sens = rolling_ecu(c, speed=10.0)
    ref, _ = rolling_ecu(c, speed=10.0)          # the request held at 1.0, no fault
    start, end = 10, 30                           # held over steps [start, end)
    live = lambda k: 0.5 if k < start else (1.0 if k < 15 else (0.2 if k < 20 else -2.0))  # noqa
    held = faults(drive_hold=True)
    for k in range(end + 1):
        a = stuck.step(Request(acceleration=live(k), velocity=10.0), sens, DT,
                       faults=held if start <= k < end else None)
        r = ref.step(Request(acceleration=live(k) if k < start else 1.0, velocity=10.0), sens,
                     DT)
        if k < end:
            assert stuck.powertrain.motor_torque == ref.powertrain.motor_torque, k
            assert a.drive == r.drive, k
        else:   # the first step off: the live stop takes the motor
            assert stuck.powertrain.motor_torque < ref.powertrain.motor_torque
        if k == end - 1:
            assert a.drive[2] > 100.0 and a.brake[0] > 100.0   # stuck drive, live brakes
            assert r.brake == (0.0,) * 4


def test_drive_stuck_holds_the_value_at_its_own_first_step_each_window():
    c = Calibration()
    ecu, sens = rolling_ecu(c, speed=10.0)
    ref, _ = rolling_ecu(c, speed=10.0)
    held = faults(drive_hold=True)
    script = [(0.3, None)] * 5 + [(0.8, held)] * 5 + [(0.3, None)] * 5 + [(1.2, held)] + \
        [(0.1, held)] * 5
    for k, (acc, f) in enumerate(script):
        ecu.step(Request(acceleration=acc, velocity=10.0), sens, DT, faults=f)
        want = 0.8 if 5 <= k < 10 else (1.2 if k >= 15 else acc)
        ref.step(Request(acceleration=want, velocity=10.0), sens, DT)
        assert ecu.powertrain.motor_torque == ref.powertrain.motor_torque, k


def test_reset_forgets_the_held_request():
    c = Calibration()
    ecu, sens = rolling_ecu(c, speed=10.0)
    ref, _ = rolling_ecu(c, speed=10.0)
    held = faults(drive_hold=True)
    ecu.step(Request(acceleration=1.0, velocity=10.0), sens, DT, faults=held)
    ecu.reset()
    for _ in range(5):
        ecu.step(Request(acceleration=0.2, velocity=10.0), sens, DT, faults=held)
        ref.step(Request(acceleration=0.2, velocity=10.0), sens, DT)
    assert ecu.powertrain.motor_torque == ref.powertrain.motor_torque


# --- brake_loss ---------------------------------------------------------------------------------

@pytest.mark.parametrize("factor", [(0.3, 1.0, 1.0, 1.0), (0.5, 0.5, 1.0, 1.0),
                                    (1.0, 1.0, 0.0, 0.0), (1.0, 1.0, 1.0, 0.25)])
def test_brake_loss_scales_each_wheels_friction_brake(factor):
    c = Calibration(regen_max_torque=0.0)        # the friction brakes alone
    healthy, sens = rolling_ecu(c)
    faulted, _ = rolling_ecu(c)
    req = Request(acceleration=-3.0, velocity=10.0)
    f = faults(brake_factor=factor)
    for _ in range(40):
        a = healthy.step(req, sens, DT)
        b = faulted.step(req, sens, DT, faults=f)
        assert b.brake == pytest.approx(tuple(k * x for k, x in zip(factor, a.brake)),
                                        rel=1e-12, abs=1e-12)
    assert min(a.brake) > 300.0


def test_brake_loss_on_the_ideal_powertrain_scales_its_brakes():
    c = Calibration(powertrain="ideal")
    healthy, sens = rolling_ecu(c)
    faulted, _ = rolling_ecu(c)
    req = Request(acceleration=-3.0, velocity=10.0)
    a = healthy.step(req, sens, DT)
    b = faulted.step(req, sens, DT, faults=faults(brake_factor=(1.0, 0.5, 1.0, 0.0)))
    assert b.brake == (a.brake[0], 0.5 * a.brake[1], a.brake[2], 0.0)


# --- steer_stuck and steer_assist_loss ----------------------------------------------------------

def test_steer_stuck_holds_the_angle_from_the_window_start_and_releases_at_its_end():
    c = Calibration(steer_rate_limit=1.0, steer_time_constant=0.05)
    ecu = Ecu(c)
    start, end = 6, 16
    angle, held_at = 0.0, None
    for k in range(end + 3):
        want_req = 0.2 if k < 10 else -0.2      # the request turns inside the window
        f = faults(steer_hold=True) if start <= k < end else None
        act = ecu.step(Request(tire_angle=want_req), None, DT, faults=f)
        if start <= k < end:
            if held_at is None:
                held_at = angle                  # the angle at onset
            assert act.tire_angle == held_at, k
        else:   # free: from wherever it is, under the normal lag and rate limit
            angle = steer(angle, want_req, DT, c.max_steer_angle, c.steer_time_constant,
                          c.steer_rate_limit)
            assert act.tire_angle == angle, k
        if k == end:
            assert act.tire_angle < held_at       # released at the first step off
    assert 0.0 < held_at < 0.2


def test_steer_assist_loss_scales_the_rate_limit():
    c = Calibration(steer_rate_limit=1.0)
    healthy, slow = Ecu(c), Ecu(c)
    f = faults(steer_rate_factor=0.25)
    a_angle = b_angle = 0.0
    for _ in range(6):
        a = healthy.step(Request(tire_angle=0.3), None, DT)
        b = slow.step(Request(tire_angle=0.3), None, DT, faults=f)
        a_angle = steer(a_angle, 0.3, DT, c.max_steer_angle, 0.0, 1.0)
        b_angle = steer(b_angle, 0.3, DT, c.max_steer_angle, 0.0, 0.25)
        assert (a.tire_angle, b.tire_angle) == (a_angle, b_angle)
    assert b.tire_angle == pytest.approx(0.25 * a.tire_angle)


# --- validation ---------------------------------------------------------------------------------

@pytest.mark.parametrize("kw, field", [
    ({"drive_factor": 1.5}, "drive_factor"), ({"drive_factor": -0.1}, "drive_factor"),
    ({"drive_factor": math.nan}, "drive_factor"), ({"drive_factor": "0.5"}, "drive_factor"),
    ({"brake_factor": (1.0, 1.0, 1.0, 1.01)}, "brake_factor"),
    ({"brake_factor": (1.0, math.inf, 1.0, 1.0)}, "brake_factor"),
    ({"brake_factor": (1.0, 1.0, 1.0)}, "brake_factor"),
    ({"steer_rate_factor": 0.0}, "steer_rate_factor"),
    ({"steer_rate_factor": 1.2}, "steer_rate_factor"),
    ({"steer_rate_factor": math.nan}, "steer_rate_factor"),
    ({"drive_hold": 1}, "drive_hold"), ({"steer_hold": "yes"}, "steer_hold"),
])
def test_a_fault_out_of_range_is_refused_by_name(kw, field):
    with pytest.raises(ValueError, match=field):
        signals.ActuatorFaults(**kw)


def test_the_bounds_themselves_are_faults():
    f = signals.ActuatorFaults(drive_factor=0.0, brake_factor=(0.0, 1.0, 0.0, 1.0),
                               steer_rate_factor=1.0)
    assert f.drive_factor == 0.0 and f.brake_factor == (0.0, 1.0, 0.0, 1.0)


# --- no fault: the car as before ----------------------------------------------------------------

@pytest.mark.parametrize("powertrain", ["ev", "ideal"])
def test_no_fault_is_bit_identical_to_no_faults_argument(powertrain):
    import ev_runs as E
    params, kinds, runs = E.make_runs(6, 600, seed=7, steer=True)
    cals = [Calibration.from_spec(E_MODEL3(), {**p, "powertrain": powertrain}) for p in params]
    plain = [Ecu(c) for c in cals]
    none_ = [Ecu(c) for c in cals]
    empty = [Ecu(c) for c in cals]
    for reqs, sens, resets, dt in runs:
        for i, (q, s) in enumerate(zip(reqs, sens)):
            if resets[i]:
                for e in (plain[i], none_[i], empty[i]):
                    e.reset()
            q = q if q is not None else Request()
            a = plain[i].step(q, s, dt)
            b = none_[i].step(q, s, dt, faults=None)
            d = empty[i].step(q, s, dt, faults=signals.ActuatorFaults())
            assert a == b == d


def E_MODEL3():
    from test_calibration import MODEL3
    return MODEL3


# --- the brake module's degraded answer (design section 2, as #198's) ---------------------------

NONE_OFF = {"esc_off": False, "tc_off": False, "abs_off": (False,) * 4, "brake_loss": False,
            "drive_loss": False, "drive_stuck": False, "steer_fault": False}


class Braking:
    """test_ecu.py's DegradedTest car: ESC on, braking in a turn at 20 m/s, wheel 2 locking
    (ABS's to release), the ESC braking the outer front."""

    def __init__(self):
        self.c = Calibration(esc_enabled=True, steer_rate_limit=1.0)
        self.w = 20.0 / self.c.wheel_radius
        self.ecu = Ecu(self.c, estimator=Given(Estimate(
            20.0, tuple(pt.Wheel(self.w, s) for s in (0.0, 0.0, -0.3, 0.0)), -0.12, 0.4)))
        self.req = Request(acceleration=-2.0, velocity=10.0, tire_angle=0.05)

    def run(self, f=None, sensors=None, steps=40):
        sensors = sensors or Sensors((self.w,) * 4, 0.6, 0.0, 0.0)
        act = None
        for _ in range(steps):
            act = self.ecu.step(self.req, sensors, DT, faults=f)
        return act


def test_no_fault_is_no_degraded_mode():
    car = Braking()
    act = car.run(faults())
    assert act.brake[1] > act.brake[0]                       # the ESC acts
    assert car.ecu.debug["degraded"] == NONE_OFF


def test_brake_loss_turns_esc_off_and_keeps_abs_on_the_healthy_channels():
    car = Braking()
    act = car.run(faults(brake_factor=(1.0, 0.5, 1.0, 1.0)))
    assert car.ecu.esc.brake == [0.0] * 4                    # ESC off
    assert act.brake[1] == pytest.approx(0.5 * act.brake[0])  # no ESC brake on the outer front
    assert car.ecu.powertrain.abs[2].factor < 1.0             # ABS still on wheel 2
    assert car.ecu.debug["degraded"] == {**NONE_OFF, "esc_off": True, "brake_loss": True}


@pytest.mark.parametrize("f, key", [({"drive_factor": 0.5}, "drive_loss"),
                                    ({"drive_hold": True}, "drive_stuck")])
def test_a_drive_fault_turns_tc_off_and_keeps_esc(f, key):
    car = Braking()
    act = car.run(faults(**f))
    assert act.brake[1] > act.brake[0]                       # the ESC still brakes
    assert car.ecu.debug["degraded"] == {**NONE_OFF, "tc_off": True, key: True}


@pytest.mark.parametrize("f, key", [({"drive_factor": 0.5}, "drive_loss"),
                                    ({"drive_hold": True}, "drive_stuck")])
def test_traction_control_is_off_on_a_drive_fault(f, key):
    c = Calibration()
    w = 5.0 / c.wheel_radius
    ecu = Ecu(c, estimator=Given(Estimate(
        5.0, tuple(pt.Wheel(w, s) for s in (0.0, 0.0, 0.5, 0.5)), 0.0, 1.0)))
    req = Request(acceleration=3.0, velocity=20.0)
    for _ in range(30):
        ecu.step(req, Sensors((w,) * 4, 0.0, 0.0, 0.0), DT)
    assert ecu.powertrain.tc.factor < 1.0                     # TC cuts, healthy
    ecu.reset()
    for _ in range(30):
        ecu.step(req, Sensors((w,) * 4, 0.0, 0.0, 0.0), DT, faults=faults(**f))
    assert ecu.powertrain.tc.factor == 1.0
    assert ecu.debug["degraded"]["tc_off"] and ecu.debug["degraded"][key]


@pytest.mark.parametrize("f", [{"steer_hold": True}, {"steer_rate_factor": 0.5}])
def test_a_steering_fault_turns_nothing_off(f):
    car = Braking()
    act = car.run(faults(**f))
    assert act.brake[1] > act.brake[0]
    assert car.ecu.powertrain.abs[2].factor < 1.0
    assert car.ecu.debug["degraded"] == {**NONE_OFF, "steer_fault": True}


def test_a_drive_fault_with_a_wheel_sensor_missing():
    car = Braking()
    car.run(faults(drive_factor=0.2), Sensors((car.w, car.w, None, car.w), 0.6, 0.0, 0.0))
    assert car.ecu.powertrain.abs[2].factor == 1.0             # base braking on wheel 2
    assert car.ecu.debug["degraded"] == {**NONE_OFF, "esc_off": True, "tc_off": True,
                                         "abs_off": (False, False, True, False),
                                         "drive_loss": True}


def test_a_brake_loss_without_the_imu():
    car = Braking()
    car.run(faults(brake_factor=(1.0, 1.0, 0.0, 1.0), steer_hold=True),
            Sensors((car.w,) * 4, None, None, None))
    assert car.ecu.debug["degraded"] == {**NONE_OFF, "esc_off": True, "tc_off": True,
                                         "brake_loss": True, "steer_fault": True}
