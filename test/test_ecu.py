"""The onboard computers as one unit: what goes in, what comes out, and that it is its parts
in order. Pure."""
import math
import unittest

from sim_vehicle_ecu import Calibration, Ecu, Request, Sensors
from sim_vehicle_ecu import powertrain as pt
from sim_vehicle_ecu.esc import Esc
from sim_vehicle_ecu.estimator import Estimate

DT = 1 / 60
# scensim #196: Ecu.debug["degraded"]'s actuator-fault keys, none of them on
NO_ACTUATOR_FAULT = {"brake_loss": False, "drive_loss": False, "drive_stuck": False,
                     "steer_fault": False}


class Given:
    """A test estimator: returns the estimate it is given."""

    def __init__(self):
        self.estimate = Estimate(0.0, None, 0.0, 1.0)

    def reset(self):
        pass

    def step(self, sensors, dt, tire_angle, activity):
        return self.estimate


def rolling(c, v):
    return Sensors((v / c.wheel_radius,) * 4)


class EcuTest(unittest.TestCase):
    def test_before_any_reading_a_standing_car_holds(self):
        c = Calibration()
        ecu = Ecu(c)
        act = ecu.step(Request(), None, DT)
        self.assertEqual(act.drive, (0.0,) * 4)
        act = None
        for _ in range(60):
            act = ecu.step(Request(), None, DT)
        self.assertAlmostEqual(act.brake[0], c.hold_brake_torque, delta=1.0)

    def test_it_drives_on_its_sensors(self):
        c = Calibration()
        ecu = Ecu(c)
        act = None
        for _ in range(60):
            act = ecu.step(Request(acceleration=1.0, velocity=20.0), rolling(c, 10.0), DT)
        self.assertAlmostEqual(ecu.estimator.speed, 10.0, delta=0.01)
        self.assertAlmostEqual(sum(act.drive), pt.feedforward(c, 1.0, 10.0) * c.wheel_radius,
                               delta=2.0)

    def test_it_is_the_steering_then_the_esc_then_the_powertrain(self):
        c = Calibration(esc_enabled=True, steer_rate_limit=1.0)
        given = Given()
        ecu = Ecu(c, estimator=given)
        ref_pt, ref_esc = pt.make(c), Esc(c)
        wheels = tuple(pt.Wheel(20.0 / c.wheel_radius, s) for s in (0.0, 0.0, -0.3, 0.0))
        given.estimate = Estimate(20.0, wheels, -0.12, 0.4)
        req = Request(acceleration=-2.0, velocity=10.0, tire_angle=0.05)
        angle = 0.0
        for _ in range(40):
            act = ecu.step(req, Sensors(yaw_rate=0.6), DT)
            angle = min(0.05, angle + 1.0 * DT)
            esc = ref_esc.step(20.0, 0.6, -0.12, angle, 0.4, DT)
            want = ref_pt.torques(req, 20.0, DT, wheels, esc)
            self.assertAlmostEqual(act.tire_angle, angle)
            self.assertEqual((act.drive, act.brake), (want.drive, want.brake))
        self.assertGreater(act.brake[1], act.brake[0])  # the ESC's outer front

    def test_the_steering_actuator_holds_the_mechanical_stop(self):
        c = Calibration()
        act = Ecu(c).step(Request(tire_angle=2.0), None, DT)
        self.assertEqual(act.tire_angle, c.max_steer_angle)

    def test_reset_forgets(self):
        c = Calibration()
        ecu = Ecu(c)
        for _ in range(60):
            ecu.step(Request(acceleration=-3.0, tire_angle=0.2), rolling(c, 10.0), DT)
        ecu.reset()
        self.assertEqual((ecu.tire_angle, ecu.estimator.speed, ecu.powertrain.pressure),
                         (0.0, 0.0, [0.0, 0.0]))
        self.assertIsNone(ecu.last)

    def test_a_stop_on_low_grip_from_the_sensors_alone(self):
        # A quarter-car per wheel on mud-like grip (mu 0.25), braked hard: from the wheel speeds
        # and the deceleration alone, ABS keeps every wheel from locking and the car stops
        # near mu g.
        c = Calibration(regen_max_torque=0.0)
        ecu = Ecu(c)
        mu, r, v = 0.25, c.wheel_radius, 15.0
        J = 0.5 * c.wheel_mass * r * r
        fz = c.mass * 9.81 / 4
        omega = [v / r] * 4
        ax, t, worst = 0.0, 0.0, 0.0
        while v > 2.0 and t < 15.0:
            act = ecu.step(Request(acceleration=-8.0), Sensors(tuple(omega), 0.0, ax, 0.0), DT)
            force = 0.0
            for i in range(4):
                for _ in range(8):
                    s = (omega[i] * r - v) / (v + 4.0)  # PhysX's slip
                    tire = max(-1.0, min(1.0, s * 4612.5 * 9.81 / fz)) * fz * mu
                    omega[i] = max(0.0, omega[i] + (-tire * r - act.brake[i]) / J * (DT / 8))
                force += tire
                if t > 0.5:  # past the first release, as a real ABS's first cycle
                    worst = min(worst, (omega[i] * r - v) / (v + 4.0))
            ax = force / c.mass
            v += ax * DT
            t += DT
        self.assertLess(t, 15.0)
        self.assertGreater(worst, -0.6)  # no wheel locked after the first cycle
        decel = (15.0 - 2.0) / t
        self.assertGreater(decel, 0.75 * mu * 9.81)
        self.assertLess(ecu.estimator.friction, 0.45)
        self.assertTrue(math.isfinite(ecu.estimator.speed))


if __name__ == "__main__":
    unittest.main()


class DegradedTest(unittest.TestCase):
    """scensim #198: a sensor fault puts the brake module in a degraded mode, as a production one
    does on a sensor fault (its warning lamps): without the yaw-rate and acceleration sensor, ESC
    and traction control are off and ABS keeps working on the wheel speeds; without a wheel's
    speed sensor, ABS is off on that wheel's channel (base braking there), and ESC and traction
    control, which need every wheel, are off. Ecu.debug["degraded"] records it."""

    def setUp(self):
        self.c = Calibration(esc_enabled=True, steer_rate_limit=1.0)
        self.given = Given()
        self.ecu = Ecu(self.c, estimator=self.given)
        w = 20.0 / self.c.wheel_radius
        self.w = w
        # wheel 2 locking under the brakes: ABS's to release
        self.given.estimate = Estimate(
            20.0, tuple(pt.Wheel(w, s) for s in (0.0, 0.0, -0.3, 0.0)), -0.12, 0.4)
        self.req = Request(acceleration=-2.0, velocity=10.0, tire_angle=0.05)

    def run_with(self, sensors, steps=40):
        act = None
        for _ in range(steps):
            act = self.ecu.step(self.req, sensors, DT)
        return act

    def test_all_sensors_there_is_no_degraded_mode(self):
        act = self.run_with(Sensors((self.w,) * 4, 0.6, 0.0, 0.0))
        self.assertGreater(act.brake[1], act.brake[0])          # the ESC acts
        self.assertLess(self.ecu.powertrain.abs[2].factor, 1.0)  # ABS on wheel 2
        self.assertEqual(self.ecu.debug["degraded"],
                         {"esc_off": False, "tc_off": False, "abs_off": (False,) * 4,
                          **NO_ACTUATOR_FAULT})

    def test_no_imu_turns_esc_and_tc_off_and_keeps_abs(self):
        act = self.run_with(Sensors((self.w,) * 4, None, None, None))
        self.assertEqual(act.brake[0], act.brake[1])             # no ESC brake on either front
        self.assertEqual(self.ecu.esc.brake, [0.0] * 4)
        self.assertLess(self.ecu.powertrain.abs[2].factor, 1.0)  # ABS still on wheel 2
        self.assertEqual(self.ecu.debug["degraded"],
                         {"esc_off": True, "tc_off": True, "abs_off": (False,) * 4,
                          **NO_ACTUATOR_FAULT})

    def test_a_missing_wheel_turns_its_abs_channel_off_and_esc_and_tc(self):
        act = self.run_with(Sensors((self.w, self.w, None, self.w), 0.6, 0.0, 0.0))
        self.assertEqual(self.ecu.powertrain.abs[2].factor, 1.0)  # base braking on wheel 2
        self.assertEqual(act.brake[0], act.brake[1])
        self.assertEqual(self.ecu.debug["degraded"],
                         {"esc_off": True, "tc_off": True, "abs_off": (False, False, True, False),
                          **NO_ACTUATOR_FAULT})

    def test_traction_control_is_off_without_the_imu(self):
        c = Calibration()
        ecu = Ecu(c, estimator=Given())
        w = 5.0 / c.wheel_radius
        # a driven (rear) wheel spinning past the slip limit: TC's to cut
        ecu.estimator.estimate = Estimate(
            5.0, tuple(pt.Wheel(w, s) for s in (0.0, 0.0, 0.5, 0.5)), 0.0, 1.0)
        req = Request(acceleration=3.0, velocity=20.0)
        for _ in range(30):
            ecu.step(req, Sensors((w,) * 4, 0.0, 0.0, 0.0), DT)
        self.assertLess(ecu.powertrain.tc.factor, 1.0)
        ecu.reset()
        for _ in range(30):
            ecu.step(req, Sensors((w,) * 4, None, None, None), DT)
        self.assertEqual(ecu.powertrain.tc.factor, 1.0)
