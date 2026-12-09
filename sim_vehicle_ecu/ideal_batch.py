"""`ideal` in batched form: N cars' onboard computers stepped at once on arrays (sim_vehicle_ecu
.batch's contract; numpy or torch, through sim_vehicle_ecu.xp).

    b = batch.load_batch("ideal", vehicle, params, seeds)

It is `Ecu` with the `ideal` powertrain. The power steering, the estimates and the stability
control are `ev`'s batched form (ev_batch.EvBatch, the same `Ecu` parts); only the powertrain
differs, and `ideal`'s has no state: the torques are the request's, through the feedforward,
the hold and the brake split (powertrain.IdealPowertrain), and the stability control's request
is not acted on, as there. Every expression is the scalar's in its order, so slot i's actuation
is the scalar car's bit for bit, within the tire angle's trig where it steers
(test/test_ideal_batch.py drives both).

`params` are calibration overrides by field name, per slot (`per_slot_params`); of the
powertrain's structure only `brake_distribution` shapes `ideal`, one value for every slot.
"""
from .ev_batch import FIELDS, EvBatch, _mn
from .signals import GEAR_NEUTRAL, GEAR_PARK, GEAR_REVERSE


class IdealBatch(EvBatch):
    """`ideal` (Ecu with the ideal powertrain) over N slots; see the module's doc."""

    powertrain = "ideal"
    structural = ("brake_distribution",)
    fields = FIELDS + ("max_drive_torque",)

    def _shape(self, c0):
        # the estimator's driven wheels: Ecu's default for a powertrain without its own
        self.front_share = 0.5
        self.drive_share = (0.25,) * 4
        self.driven = (True,) * 4

    def _activity(self, hl):
        """Ecu._activity for `ideal`: no motor of its own, the torques are the request."""
        return hl & self.last_braking, hl & self.last_driving

    def _ideal(self, gear, acc, vel, v, d, df, dh, bf):
        """powertrain.IdealPowertrain.torques over N slots, its faults as Ecu hands them."""
        xp, p, n, dbg = self.xp, self.p, self.n, self.debug
        r = p["wheel_radius"]
        park, neutral = gear == GEAR_PARK, gear == GEAR_NEUTRAL
        hold = park | ((xp.abs(vel) < 0.01) & (acc <= 0.01) & (xp.abs(v) < 0.1))
        direction = xp.where(gear == GEAR_REVERSE, -1.0, 1.0)
        along = direction * v

        def push_of(a):   # powertrain.feedforward
            return p["mass_ff"] * a - self._road_load(along) + p["damp4"] * along / p["r2"]

        push = push_of(acc)
        idle = hold | neutral
        pushing = ~idle & (push >= 0)
        braking = ~idle & ~pushing
        drive_t = xp.where(pushing, direction * _mn(xp, p["max_drive_torque"], push * r / 4),
                           0.0)
        front = self._brake_split(-acc)
        total = -push * r
        bf_t = _mn(xp, total * front / 2, p["max_brake_torque"])
        br_t = _mn(xp, total * (1 - front) / 2, p["max_brake_torque"])
        hold_t = p["hold_brake_torque"]
        brake_f = xp.where(hold, hold_t, xp.where(braking, bf_t, 0.0))
        brake_r = xp.where(hold, hold_t, xp.where(braking, br_t, 0.0))
        # drive_stuck: the drive from the held request, the brakes from the live one
        held = push_of(self.held_acc)
        held_t = xp.where(held >= 0, direction * _mn(xp, p["max_drive_torque"], held * r / 4),
                          0.0)
        drive_t = xp.where(dh & ~neutral & ~park, held_t, drive_t) * df
        dbg.update(hold=hold, neutral=neutral & ~hold, reverse=direction < 0, park=park,
                   pushing=pushing, braking=braking)
        out_d, out_b = xp.zeros((n, 4)), xp.zeros((n, 4))
        floor = p["brake_floor"]
        last_braking = xp.zeros(n, xp.bool)
        for i in range(4):
            out_d[:, i] = drive_t
            out_b[:, i] = (brake_f if i < 2 else brake_r) * bf[:, i]
            last_braking = last_braking | (out_b[:, i] > floor)
        self.last_braking = last_braking
        self.last_driving = drive_t != 0.0
        self.has_last = xp.ones(n, xp.bool)
        return {"drive": out_d, "brake": out_b, "tire_angle": xp.copy(d)}


__all__ = ["IdealBatch"]
