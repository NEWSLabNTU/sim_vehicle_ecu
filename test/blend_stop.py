"""A straight stop through the regen fade on a point-mass car (scensim issue 222's M0 harness):
the `ev` Ecu's actuation every step, and the car's speed, from 6 m/s at a steady request.

    python3 test/blend_stop.py

prints the fingerprint of today's car (no lead) per request, which test_blend.py holds the lead
0.0 to: the SHA-256 of every step's floats, so a change in the last bit shows."""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from sim_vehicle_ecu.calibration import Calibration      # noqa: E402
from sim_vehicle_ecu.ecu import Ecu                       # noqa: E402
from sim_vehicle_ecu.powertrain import road_load          # noqa: E402
from sim_vehicle_ecu.signals import Request, Sensors      # noqa: E402

DT = 1.0 / 480.0      # 60 Hz physics, 8 vehicle substeps
START = 6.0           # m/s
REQUESTS = (-1.0, -2.5, -4.0)


def stop(request, cal=None, until=0.2):
    """[(t, v, a, drive torques, brake torques)] of a stop at `request` m/s^2 from START."""
    c = cal or Calibration()
    ecu = Ecu(c)
    m = c.mass + 4 * 0.5 * c.wheel_mass
    r = c.wheel_radius
    v, a, t, out = START, 0.0, 0.0, []
    # the motor and the hydraulics settle at a steady speed first
    for _ in range(int(0.5 / DT)):
        ecu.step(Request(0.0, START, 0.0), Sensors(wheel_speeds=(v / r,) * 4, accel_x=0.0), DT)
    while v > until and t < 10.0:
        act = ecu.step(Request(request, 0.0, 0.0), Sensors(wheel_speeds=(v / r,) * 4,
                                                           accel_x=a), DT)
        f = (sum(act.drive) - sum(act.brake)) / r + road_load(c, v) \
            - 4 * c.wheel_damping_rate * v / r ** 2
        a = f / m
        v = max(0.0, v + a * DT)
        t += DT
        out.append((t, v, a, tuple(act.drive), tuple(act.brake)))
    return out


def fingerprint(trace):
    return hashlib.sha256(repr(trace).encode()).hexdigest()


if __name__ == "__main__":
    for q in REQUESTS:
        print(q, fingerprint(stop(q)))
