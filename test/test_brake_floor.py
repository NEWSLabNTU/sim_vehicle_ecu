"""The brake floor: a releasing brake below it is released (PhysX's sticky-tire hold). It is the
car's: a 5 kg RC car's whole braking is a fraction of the road car's 50 N m. It cuts only a brake
being let off, toward no request; a standing request below it brakes (scensim #167: below 1 m/s,
where regen has faded, a request under about 0.3 m/s^2 used to brake nothing)."""
import unittest


from sim_vehicle_ecu import powertrain as pt
from sim_vehicle_ecu.actuators import BRAKE_FLOOR
from sim_vehicle_ecu.calibration import Calibration
from sim_vehicle_ecu import batch as B
from sim_vehicle_ecu.signals import GEAR_DRIVE, Request, Sensors

from test_calibration import MODEL3

DT = 1 / 180
# AutoSDV car A's twin: 5 kg, 52 mm wheels, 1 N m brakes, a motor whose regen is tiny
SMALL = dict(powertrain="ev", mass=5.0, wheel_radius=0.052, wheel_mass=0.4, max_brake_torque=1.0,
             hold_brake_torque=0.5, gear_ratio=8.0, motor_peak_torque=0.15, motor_peak_power=60.0,
             motor_max_rpm=3000.0, regen_max_torque=0.03, regen_max_power=20.0, abs_enabled=False,
             brake_dead_time=0.05, brake_time_constant=0.05, wheel_damping_rate=0.002)


def brake_after(c, decel, speed=1.5, seconds=0.5, velocity=0.0, m=None):
    """The last step's per-wheel friction torques and the powertrain's debug state."""
    m = m or pt.make(c)
    out = None
    for _ in range(round(seconds / DT)):
        w = [pt.Wheel(speed / c.wheel_radius, 0.0)] * 4
        out = m.torques(Request(-decel, velocity, 0.0, GEAR_DRIVE), speed, DT, w)
    return out.brake, m.debug, m


class BrakeFloor(unittest.TestCase):
    def test_the_default_is_the_road_cars(self):
        self.assertEqual(Calibration().brake_floor, BRAKE_FLOOR)

    def test_a_small_car_with_the_road_floor_gets_the_friction_it_asks(self):
        # the twin once got none: ~0.1 N m per wheel asked, all under 50 N m (#167)
        brake, dbg, _ = brake_after(Calibration(**SMALL), 2.5)
        front, rear = dbg["friction_request"]
        self.assertGreater(front, 0.05)
        for got, want in zip(brake, (front, front, rear, rear)):
            self.assertAlmostEqual(got, want, delta=0.01 * want)

    def test_a_small_car_with_its_own_floor_gets_the_friction_it_asks(self):
        brake, dbg, _ = brake_after(Calibration(**SMALL, brake_floor=0.005), 2.5)
        front, rear = dbg["friction_request"]
        self.assertGreater(front, 0.05)
        for got, want in zip(brake, (front, front, rear, rear)):
            self.assertAlmostEqual(got, want, delta=0.01 * want)


class LowSpeedRequest(unittest.TestCase):
    """#167: the Model 3 at 0.05 m/s asked -0.1 m/s^2 (regen faded below 1 m/s): ~15-20 N m a
    wheel, under the 50 N m floor."""

    def setUp(self):
        self.c = Calibration.from_spec(MODEL3)

    def test_a_light_request_at_walking_speed_brakes(self):
        brake, dbg, _ = brake_after(self.c, 0.1, speed=0.05, seconds=1.0, velocity=0.25)
        front, rear = dbg["friction_request"]
        self.assertGreater(front, 1.0)
        self.assertLess(front, self.c.brake_floor)
        for got, want in zip(brake, (front, front, rear, rear)):
            self.assertAlmostEqual(got, want, delta=0.01 * want)

    def test_a_brake_let_off_is_released_below_the_floor(self):
        # PhysX's sticky tyres: a pressure decaying toward 0 must end, not linger at 1e-10 N m
        _, _, m = brake_after(self.c, 3.0, speed=1.5, seconds=0.5)
        brake, _, _ = brake_after(self.c, 0.0, speed=1.5, seconds=0.5, velocity=1.5, m=m)
        self.assertEqual(max(brake), 0.0)

    def test_the_batch_brakes_as_the_scalar_car(self):
        b = B.load_batch("ev", MODEL3, None, [0])
        v = 0.05
        w = v / self.c.wheel_radius
        cmds = B.commands_to_batch("autoware", [Request(-0.1, 0.25, 0.0, GEAR_DRIVE)])
        sens = B.sensors_to_batch([Sensors(wheel_speeds=(w,) * 4)])
        for _ in range(round(1.0 / DT)):
            act = B.batch_to_actuations(b.step_batch(cmds, sens, DT))[0]
        self.assertGreater(max(act.brake), 1.0)


if __name__ == "__main__":
    unittest.main()
