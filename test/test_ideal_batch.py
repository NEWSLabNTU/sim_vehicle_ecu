"""`ideal`'s batched form against its scalar form (`Ecu` with the ideal powertrain): N slots,
each its own scripted drive (ev_runs.py), the scalar car per slot alongside, every actuation
compared every step across resets of some slots mid-run, sensor dropouts and actuator faults
(scensim #196); the powertrain's branches asserted taken. Then torch against numpy, bit for bit.

`ideal` ran as a LoopBatch (one Python step per slot) until it had this form; nothing here may
change what a car does, so the scalar form is the reference throughout."""
import sys

import numpy as np
import pytest

from sim_vehicle_ecu import batch as B
from sim_vehicle_ecu.calibration import Calibration
from sim_vehicle_ecu.ecu import Ecu

import ev_runs as E
from test_calibration import MODEL3

N, STEPS = 12, 1200
EXACT = sys.version_info < (3, 12)     # test_ev_batch.py: 3.12's sum() is compensated
RTOL = 1e-9                            # test_ev_batch.py: xp.sin_cos in a car that steers
# the ideal powertrain's branches (powertrain.IdealPowertrain)
BRANCHES = ("hold", "park", "neutral", "reverse", "pushing", "braking", "sensor_dropout",
            "reset")


def cars(params):
    return [Ecu(Calibration.from_spec(MODEL3, {**p, "powertrain": "ideal"})) for p in params]


def test_ideal_has_a_vectorised_batch():
    b = B.load_batch("ideal", MODEL3, None, [1, 2, 3])
    assert b.vectorised and b.n == 3 and B.require_vectorised(b) is b
    assert b.driven == (True,) * 4 and b.commands == "autoware"


def test_each_slot_is_its_scalar_car_bit_for_bit():
    params, kinds, runs = E.make_runs(N, STEPS, seed=1)
    b = B.load_batch("ideal", MODEL3, params, list(range(N)))
    hits = {}
    worst = E.compare(b, cars(params), runs, rtol=None if EXACT else 1e-12, hits=hits,
                      state=False)
    assert worst == 0.0 or not EXACT
    got = E.folded(hits)
    missing = [k for k in BRANCHES if not got.get(k)]
    assert not missing, (missing, got)


def test_a_car_that_steers_is_its_scalar_car_within_the_trig_tolerance():
    params, kinds, runs = E.make_runs(21, STEPS, seed=3, steer=True)
    b = B.load_batch("ideal", MODEL3, params, list(range(21)))
    worst = E.compare(b, cars(params), runs, rtol=RTOL, atol=1e-9, state=False)
    assert worst < 1e-12


def test_actuator_faults_are_the_scalar_cars():
    params, kinds, runs = E.make_runs(N, STEPS, seed=5, steer=True)
    faults, onsets = E.actuator_faults(N, STEPS, seed=6)
    assert all(onsets), "every slot gets a fault window"
    b = B.load_batch("ideal", MODEL3, params, list(range(N)))
    worst = E.compare(b, cars(params), runs, rtol=RTOL, atol=1e-9, faults=faults, state=False)
    assert worst < 1e-12


def test_the_step_length_may_change_every_step():
    params, kinds, runs = E.make_runs(N, 400, seed=7, dts=lambda k: (0.01, 0.02, 1 / 60)[k % 3])
    b = B.load_batch("ideal", MODEL3, params, list(range(N)))
    worst = E.compare(b, cars(params), runs, rtol=None if EXACT else 1e-12, state=False)
    assert worst == 0.0 or not EXACT


def test_per_slot_numbers_are_the_slots_own():
    p = [{"hold_brake_torque": 300.0, "max_drive_torque": 900.0},
         {"hold_brake_torque": 700.0, "max_drive_torque": 1500.0}]
    params, kinds, runs = E.make_runs(2, 300, seed=9)
    params = [{**a, **b} for a, b in zip(params, p)]
    b = B.load_batch("ideal", MODEL3, params, [1, 2])
    E.compare(b, cars(params), runs, rtol=None if EXACT else 1e-12, state=False)


def _devices():
    try:
        import torch
    except ImportError:
        return ["cpu"]
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _to(d, device):
    import torch
    return {k: (_to(v, device) if isinstance(v, dict) else
                torch.as_tensor(np.asarray(v), device=device)) for k, v in d.items()}


@pytest.mark.parametrize("device", _devices())
def test_torch_equals_numpy_bit_for_bit(device):
    torch = pytest.importorskip("torch")
    n = 16
    params, kinds, runs = E.make_runs(n, 600, seed=11, steer=True)
    faults, _ = E.actuator_faults(n, 600, seed=12)
    a = B.load_batch("ideal", MODEL3, params, list(range(n)))
    t = B.load_batch("ideal", MODEL3, params, list(range(n)), array_api="torch", device=device)
    a.reset_batch(np.ones(n, bool))
    t.reset_batch(torch.ones(n, dtype=torch.bool, device=device))
    for k, (reqs, sens, resets, dt) in enumerate(runs):
        if resets.any():
            a.reset_batch(resets)
            t.reset_batch(torch.as_tensor(resets, device=device))
        c, s = B.commands_to_batch("autoware", reqs), B.sensors_to_batch(sens)
        f = B.faults_to_batch(faults[k])
        x = B.checked_batch(a.step_batch(c, s, dt, faults=f), n)
        y = B.checked_batch(t.step_batch(_to(c, device), _to(s, device), dt,
                                         faults=_to(f, device)), n)
        for name in ("drive", "brake", "tire_angle"):
            assert (np.asarray(x[name]).tobytes()
                    == y[name].detach().cpu().numpy().tobytes()), (k, name)
