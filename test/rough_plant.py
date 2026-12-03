"""A small closed-loop car for the rough-road detection's smooth-road set (scensim #25): the
`ev` Ecu drives it, and its sensors are the car's, so the wheel speeds are what a car on a
smooth road would show. ev_runs.py's open-loop scripts set wheel speeds no car has (a front
locked before any brake acts, steered fronts rolling at v / R), which a rough-road detection
rightly calls rough.

Every number is the spec's, none tuned: the Model 3 as Isaac and CARLA run it (body
carla-0.9.16: test_calibration.MODEL3, through Calibration.from_spec), and the spec's tyre,
`tires.friction_vs_slip` (sim_vehicle_spec 717e771): full grip up to a slip of 0.1, falling
linearly to 0.8 with the wheel locked. Each wheel spins by its own torques (drive, brake, the
tyre's force, its inertia from the spec's wheel mass as a disc); the car moves by the tyres'
forces and turns kinematically at the actuated tire angle (Ackermann-free bicycle, the spec's
wheel base); the road's speed along each wheel comes from its place and the fronts' steering.
Not modelled: load transfer (equal load per wheel), lateral tyre forces, the suspension.

One manoeuvre is not smooth: `curb`, a 0.10 m curb under the front left wheel at 10 m/s. Its
contact point jumps to the curb's edge, so for the climb (sqrt(2 r h) of travel) the road under
the wheel moves at v cos(theta), theta the contact's angle from below the axle, and the load
on that wheel doubles; then the road is level again. Pure Python, pytest-free."""
import math

from sim_vehicle_ecu.calibration import G, Calibration
from sim_vehicle_ecu.ecu import Ecu
from sim_vehicle_ecu.signals import Request, Sensors

DT = 1 / 240
# sim_vehicle_spec 717e771, vehicles/tesla_model3.yaml, tires.friction_vs_slip
FRICTION_VS_SLIP = ((0.0, 1.0), (0.1, 1.0), (1.0, 0.8))
CURB_HEIGHT = 0.10  # m


def grip(slip):
    """The spec's table, linear between points: the share of mu x load the tyre gives."""
    s = min(abs(slip), 1.0)
    for (s0, g0), (s1, g1) in zip(FRICTION_VS_SLIP, FRICTION_VS_SLIP[1:]):
        if s <= s1:
            return g0 + (g1 - g0) * (s - s0) / (s1 - s0)
    return FRICTION_VS_SLIP[-1][1]


def tyre(slip):
    """Force over mu x load: rising linearly to the table's grip at the peak slip, then the
    table (its first point is the force's limit, not a force at zero slip)."""
    peak = FRICTION_VS_SLIP[1][0]
    s = abs(slip)
    f = s / peak * grip(peak) if s < peak else grip(s)
    return math.copysign(f, slip)


class Car:
    def __init__(self, cal, v=0.0, mu=1.0):
        self.c, self.mu = cal, mu
        self.ecu = Ecu(cal)
        self.v, self.yaw, self.a, self.x = v, 0.0, 0.0, 0.0
        r = cal.wheel_radius
        self.spin = [v / r] * 4
        self.inertia = 0.5 * cal.wheel_mass * r * r
        self.curb_at = None  # x of the curb under the front left wheel, m

    def roads(self, angle):
        """The road's speed along each wheel, and each wheel's load factor."""
        c, v, w = self.c, self.v, self.yaw
        half, cd, sd = c.wheel_tread / 2, math.cos(angle), math.sin(angle)
        roads = [(v - w * half) * cd + w * c.wheel_base * sd,
                 (v + w * half) * cd + w * c.wheel_base * sd,
                 v - w * half, v + w * half]
        loads = [1.0] * 4
        if self.curb_at is not None:
            r, h = c.wheel_radius, CURB_HEIGHT
            climb = math.sqrt(2 * r * h - h * h)  # the edge's distance ahead of the axle
            d = self.x - (self.curb_at - climb)
            if 0.0 <= d < climb:  # the contact at the edge: theta from below the axle
                theta = math.asin(min((climb - d) / r, 1.0))
                roads[0] *= math.cos(theta)
                loads[0] = 2.0
        return roads, loads

    def sensors(self):
        return Sensors(tuple(self.spin), self.yaw, self.a, self.v * self.yaw)

    def step(self, request):
        c, r = self.c, self.c.wheel_radius
        act = self.act = self.ecu.step(request, self.sensors(), DT)
        roads, loads = self.roads(act.tire_angle)
        force = 0.0
        for i, u in enumerate(roads):
            slip = (self.spin[i] * r - u) / max(abs(u), 1.0)
            f = self.mu * c.mass * G / 4 * loads[i] * tyre(slip)
            w = self.spin[i] + (act.drive[i] - f * r) / self.inertia * DT
            brake = act.brake[i] / self.inertia * DT  # opposes the spin, never reverses it
            self.spin[i] = math.copysign(max(abs(w) - brake, 0.0), w) if w else 0.0
            force += f
        self.a = force / c.mass
        self.v = max(0.0, self.v + self.a * DT)
        self.x += self.v * DT
        self.yaw = self.v * math.tan(act.tire_angle) / c.wheel_base
        return act


def _hold(v, seconds, angle=0.0):
    return [(seconds, Request(0.0, v, angle))]


def _sweep(v, amplitude, period):
    return [(DT, Request(0.0, v, amplitude * math.sin(2 * math.pi * k * DT / period)))
            for k in range(round(period / DT))]


def manoeuvres(cal):
    """(name, start speed, road mu, legs [(seconds, request)], curb x or None)."""
    lock = cal.max_steer_angle
    # a fast sweeping turn: 0.3 g at 25 m/s on the spec's wheel base
    sweep = math.atan(0.3 * G * cal.wheel_base / 25.0 ** 2)
    return [
        ("cruise", 20.0, 1.0, _hold(20.0, 4.0), None),
        ("launch_dry", 0.0, 1.0, _hold(0.0, 1.0) + [(5.0, Request(3.0, 25.0))], None),
        ("launch_ice_tc", 0.0, 0.15, _hold(0.0, 1.0) + [(5.0, Request(4.0, 25.0))], None),
        ("stop_dry", 25.0, 1.0, _hold(25.0, 1.0) + [(6.0, Request(-4.0, 0.0))], None),
        ("stop_dry_abs", 25.0, 1.0, _hold(25.0, 1.0) + [(5.0, Request(-9.5, 0.0))], None),
        ("stop_ice_abs", 20.0, 0.2, _hold(20.0, 1.0) + [(8.0, Request(-6.0, 0.0))], None),
        ("lane_change", 22.0, 1.0, _hold(22.0, 1.0) + _sweep(22.0, 0.04, 3.0)
         + _hold(22.0, 1.0), None),
        ("lane_change_ice", 15.0, 0.3, _hold(15.0, 1.0) + _sweep(15.0, 0.05, 3.0)
         + _hold(15.0, 1.0), None),
        ("parking_full_lock", 2.0, 1.0, _hold(2.0, 1.0) + _sweep(2.0, lock, 4.0)
         + _hold(2.0, 2.0, lock) + _hold(2.0, 2.0, -lock), None),
        ("sweeping_turn", 25.0, 1.0, _hold(25.0, 1.0) + _hold(25.0, 6.0, sweep), None),
        ("brake_in_turn", 15.0, 1.0, _hold(15.0, 1.0, 0.1) + [(4.0, Request(-4.0, 0.0, 0.1))],
         None),
        ("curb", 10.0, 1.0, _hold(10.0, 4.0), 15.0),
    ]


def drive(cal, name):
    """Yield the car after each step of manoeuvre `name` under calibration `cal`."""
    for n, v0, mu, legs, curb in manoeuvres(cal):
        if n != name:
            continue
        car = Car(cal, v0, mu)
        car.curb_at = curb
        for seconds, req in legs:
            for _ in range(max(1, round(seconds / DT))):
                car.step(req)
                yield car
        return
    raise KeyError(name)


def model3():
    import test_calibration
    return Calibration.from_spec(test_calibration.MODEL3)
