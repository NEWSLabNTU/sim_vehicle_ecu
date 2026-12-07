"""`ev`'s batched form (sim_vehicle_ecu.ev_batch) against its scalar form, `Ecu`: N slots, each
its own scripted drive and calibration (ev_runs.py), the scalar car per slot alongside, every
actuation (drive and brake per wheel, tire angle) and the state behind it compared every step,
across resets of some slots mid-run; every branch asserted taken. Then torch against numpy, bit
for bit, on the CPU and on a GPU, and no host sync in a GPU step."""
import sys

import numpy as np
import pytest

from sim_vehicle_ecu import batch as B
from sim_vehicle_ecu.ecu import Ecu
from sim_vehicle_ecu.calibration import Calibration
from sim_vehicle_ecu.ev_batch import EvBatch
from sim_vehicle_ecu.signals import Request, Sensors

import ev_runs as E
from test_calibration import MODEL3

N, STEPS = 12, 1200
# Python 3.12's sum() is compensated: the scalar form's wheel sums have other last bits there
# (batch.py), so on 3.12 the comparison with the scalar form allows for them.
EXACT = sys.version_info < (3, 12)
# The tolerance where the forms cannot be equal: the tire angle's sin/cos/tan (xp.sin_cos, not
# math's; within 4 ulp) in a car that steers. Seen: 7e-16 relative at most.
RTOL = 1e-9


def batch_and_cars(config, params, **kw):
    per = [{**E.CONFIGS[config], **p} for p in params]
    return (B.load_batch("ev", MODEL3, per, list(range(len(per))), **kw),
            E.scalar_cars(MODEL3, params, E.CONFIGS[config]))


def test_ev_has_a_vectorised_batch():
    b = B.load_batch("ev", MODEL3, None, [1, 2, 3])
    assert isinstance(b, EvBatch) and b.vectorised and b.n == 3
    assert B.require_vectorised(b) is b
    assert b.driven == (False, False, True, True) and b.commands == "autoware"


@pytest.mark.parametrize("config", list(E.CONFIGS))
def test_each_slot_is_its_scalar_car_bit_for_bit(config):
    params, kinds, runs = E.make_runs(N, STEPS, seed=1)
    b, cars = batch_and_cars(config, params)
    hits = {}
    worst = E.compare(b, cars, runs, rtol=None if EXACT else 1e-12, hits=hits)
    assert worst == 0.0 or not EXACT
    got = E.folded(hits)
    need = E.BRANCHES if config == "rear_open" else (
        "abs_release", "abs_reapply", "tc_cut", "esc_oversteer", "hold", "reverse",
        "regen_blend", "slip_event_start", "axle_mu_found", "reset")
    missing = [k for k in need if not got.get(k)]
    assert not missing, (missing, got)
    if config in ("rear_locked", "rear_lsd"):
        assert got.get("diff_transfer"), got
    if config == "rear_lsd":
        assert got.get("diff_slipping"), got


def test_a_car_that_steers_is_its_scalar_car_within_the_trig_tolerance():
    params, kinds, runs = E.make_runs(21, STEPS, seed=3, steer=True)   # 3 slots of each kind
    b, cars = batch_and_cars("rear_open", params)
    hits = {}
    worst = E.compare(b, cars, runs, rtol=RTOL, atol=1e-9, hits=hits)
    assert worst < 1e-12
    got = E.folded(hits)
    missing = [k for k in E.BRANCHES + E.STEERING if not got.get(k)]
    assert not missing, (missing, got)


def test_the_step_length_may_change_every_step():
    """The lags' factors per dt, the dead time's ring as dt shrinks (1/60 s to 1/600 s)."""
    dts = lambda k: 1 / 60 if k < 150 else ((1 / 240, 1 / 120)[k % 2] if k < 500 else 1 / 600)  # noqa
    params, kinds, runs = E.make_runs(N, 900, seed=5, dts=dts)
    b, cars = batch_and_cars("rear_open", params)
    E.compare(b, cars, runs, rtol=None if EXACT else 1e-12)
    assert b.dead.k >= int(0.1 / (1 / 600)) + 3


def test_no_command_yet_is_a_default_request():
    b = B.load_batch("ev", MODEL3, None, [1, 2])
    car = Ecu(Calibration.from_spec(MODEL3, {"powertrain": "ev"}))
    b.reset_batch(np.ones(2, bool))
    s = Sensors((5.0,) * 4, 0.0, 0.0, 0.0)
    for k in range(50):
        cmds = B.commands_to_batch("autoware", [None, Request()])
        act = B.batch_to_actuations(b.step_batch(cmds, B.sensors_to_batch([s, s]), E.DT))
        want = car.step(Request(), s, E.DT)
        assert E._bits(act[0].brake) == E._bits(want.brake) == E._bits(act[1].brake)
        assert E._bits(act[0].drive) == E._bits(want.drive)


def test_the_scalar_of_the_batch_is_the_scalar_car():
    class EvOne(B.ScalarOf):
        batch = EvBatch
    params, kinds, runs = E.make_runs(6, 400, seed=7)
    for i in range(6):
        one = EvOne(MODEL3, {**params[i]}, 0)
        car = E.scalar_cars(MODEL3, [params[i]], {})[0]
        for reqs, sens, resets, dt in runs:
            if resets[i]:
                one.reset()
                car.reset()
            a, w = one.step(reqs[i], sens[i], dt), car.step(reqs[i], sens[i], dt)
            if EXACT:
                assert E._bits(a.drive + a.brake) == E._bits(w.drive + w.brake)


def test_the_powertrain_shape_is_one_for_every_slot():
    with pytest.raises(B.BatchError, match="'diff_type' differs across slots"):   # per_key's
        B.load_batch("ev", MODEL3, [{"diff_type": "open"}, {"diff_type": "locked"}], [1, 2])
    with pytest.raises(B.BatchError, match="'front_drive_share' differs between slots"):
        B.load_batch("ev", MODEL3, [{"drive_axle": "all", "front_drive_share": x}
                                    for x in (0.3, 0.5)], [1, 2])
    with pytest.raises(B.BatchError, match="drive_axle 'side'"):
        B.load_batch("ev", MODEL3, {"drive_axle": "side"}, [1])
    with pytest.raises(B.BatchError, match=r"a mask of shape \(3,\), not \(2,\)"):
        B.load_batch("ev", MODEL3, None, [1, 2]).reset_batch(np.ones(3, bool))


def test_per_slot_numbers_are_arrays_shared_ones_too():
    b = B.load_batch("ev", MODEL3, [{"esc_enabled": True}, {"esc_enabled": False}], [1, 2])
    assert b.p["esc_enabled"].tolist() == [True, False]
    assert b.p["mass"].tolist() == [1760.0, 1760.0]


# --- torch ----------------------------------------------------------------------------------

def _torch():
    return pytest.importorskip("torch")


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


def _bits_t(a):
    a = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
    return a.tobytes()


@pytest.mark.parametrize("faults", [False, True])
@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("config", ["rear_open", "rear_lsd", "all_open_static"])
def test_torch_equals_numpy_bit_for_bit(device, config, faults):
    """Steering included: xp.sin_cos is the same in every namespace (32 slots at most on a GPU
    shared with others). `faults`: single channels missing too (scensim #198)."""
    torch = _torch()
    n = 16
    params, kinds, runs = E.make_runs(n, 600, seed=11, steer=True)
    if faults:
        runs = E.channel_faults(runs, seed=12, share=0.01)
    per = [{**E.CONFIGS[config], **p} for p in params]
    a = B.load_batch("ev", MODEL3, per, list(range(n)))
    t = B.load_batch("ev", MODEL3, per, list(range(n)), array_api="torch", device=device)
    assert t.xp.device.type == device
    a.reset_batch(np.ones(n, bool))
    t.reset_batch(torch.ones(n, dtype=torch.bool, device=device))
    for reqs, sens, resets, dt in runs:
        if resets.any():
            a.reset_batch(resets)
            t.reset_batch(torch.as_tensor(resets, device=device))
        c, s = B.commands_to_batch("autoware", reqs), B.sensors_to_batch(sens)
        x = B.checked_batch(a.step_batch(c, s, dt), n)
        y = B.checked_batch(t.step_batch(_to(c, device), _to(s, device), dt), n)
        assert y["drive"].device.type == device
        for f in ("drive", "brake", "tire_angle"):
            assert _bits_t(x[f]) == _bits_t(y[f]), f


def test_a_gpu_step_never_waits_for_the_device(monkeypatch):
    """After a warm step (the lag factors for this dt and the dead time's ring are made once,
    from the host), a step brings nothing back: any bool(), item(), tolist(), nonzero() or copy
    to the host raises, and so does any synchronising call under torch's sync debug mode."""
    torch = _torch()
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    n = 32
    params, kinds, runs = E.make_runs(n, 80, seed=13, steer=True)
    t = B.load_batch("ev", MODEL3, params, list(range(n)), array_api="torch", device="cuda")
    t.reset_batch(torch.ones(n, dtype=torch.bool, device="cuda"))
    feed = [(_to(B.commands_to_batch("autoware", q), "cuda"), _to(B.sensors_to_batch(s), "cuda"),
             torch.as_tensor(r, device="cuda"), dt) for q, s, r, dt in runs]
    t.step_batch(feed[0][0], feed[0][1], feed[0][3])
    torch.cuda.synchronize()

    def refuse(name):
        def f(*a, **k):
            raise AssertionError(f"host sync in step_batch: Tensor.{name}")
        return f
    for name in ("__bool__", "item", "tolist", "nonzero", "__float__", "__int__", "cpu",
                 "numpy"):
        monkeypatch.setattr(torch.Tensor, name, refuse(name))
    monkeypatch.setattr(torch, "nonzero", refuse("torch.nonzero"))
    debug = hasattr(torch.cuda, "set_sync_debug_mode")
    if debug:
        torch.cuda.set_sync_debug_mode("error")
    try:
        for c, s, r, dt in feed[1:]:
            t.reset_batch(r)
            t.step_batch(c, s, dt)
    finally:
        if debug:
            torch.cuda.set_sync_debug_mode("default")


def test_a_steer_limit_past_sin_cos_is_refused():
    """xp.sin_cos is accurate for |x| <= 1.6 only (241): a car steering further is refused."""
    import pytest
    from sim_vehicle_ecu.batch import BatchError
    with pytest.raises(BatchError, match="max_steer_angle"):
        B.load_batch("ev", MODEL3, {"max_steer_angle": 1.7}, [1, 2])


def test_a_wheel_settling_from_a_wheelspin_is_the_scalar_cars():
    """Issue 106's detector change, slot for slot: the scalar's run of a wheel coming down from
    a wheelspin into regen at a release of 0.15 (test_regen_slip's case), its every request and
    sensor reading replayed into the batch, gives the same actuation bit for bit."""
    import test_regen_slip as R
    over = {"regen_slip_release": 0.15}
    c = Calibration.from_spec(MODEL3, dict(over, powertrain="ev"))
    feed = []

    class Rec(Ecu):
        def step(self, request, sensors, dt):
            out = super().step(request, sensors, dt)
            feed.append((request, sensors, dt, out))
            return out
    for spin in (1.3, 2.0):
        feed.clear()
        R.drive(c, -1.2, 1.0, 0.3, 0.2, sliding=1.0, spin=spin, ecu=Rec(c))
        b = B.load_batch("ev", MODEL3, over, [0])
        b.reset_batch(np.ones(1, bool))
        for request, sensors, dt, want in feed:
            act = B.batch_to_actuations(b.step_batch(B.commands_to_batch("autoware", [request]),
                                                     B.sensors_to_batch([sensors]), dt))[0]
            assert E._bits(act.drive) == E._bits(want.drive), spin
            assert E._bits(act.brake) == E._bits(want.brake), spin


# --- scensim #198: one sensor channel missing (a sensor fault) ---------------------------------

@pytest.mark.parametrize("config", ["rear_open", "front_open"])
def test_a_slot_with_one_channel_missing_is_its_scalar_car_bit_for_bit(config):
    params, kinds, runs = E.make_runs(N, STEPS, seed=11)
    runs = E.channel_faults(runs, seed=11)
    missing = sum(1 for _, sens, _, _ in runs for s in sens if s is not None
                  and (None in s.wheel_speeds or s.yaw_rate is None))
    assert missing > 200   # the windows did land
    b, cars = batch_and_cars(config, params)
    worst = E.compare(b, cars, runs, rtol=None if EXACT else 1e-12)
    assert worst == 0.0 or not EXACT


def test_the_batch_keys_carry_a_missing_channel_and_back():
    s = Sensors((5.0, None, 5.0, 5.0), 0.1, 0.2, 0.3)
    i = Sensors((5.0,) * 4, None, None, None)
    a = B.sensors_to_batch([s, i, None])
    assert a["valid"].tolist() == [True, True, False]
    assert a["valid_wheels"].tolist() == [[True, False, True, True], [True] * 4, [False] * 4]
    assert a["valid_imu"].tolist() == [True, False, False]
    assert a["wheel_speeds"][0, 1] == 0.0 and a["yaw_rate"][1] == 0.0
    back = B.batch_to_sensors(a)
    assert back[0] == s and back[1] == i and back[2] is None
    # all channels there: no new keys, today's dict
    assert "valid_wheels" not in B.sensors_to_batch([Sensors((5.0,) * 4, 0.0, 0.0, 0.0)])


def test_a_car_that_steers_with_a_channel_missing_is_its_scalar_car_within_the_trig_tolerance():
    """Without the IMU the estimate and the ESC take the bicycle's yaw rate, whose tan is
    xp.sin_cos's in the batch and math's in the scalar form."""
    params, kinds, runs = E.make_runs(21, STEPS, seed=13, steer=True)
    runs = E.channel_faults(runs, seed=13)
    b, cars = batch_and_cars("rear_open", params)
    worst = E.compare(b, cars, runs, rtol=RTOL, atol=1e-9)
    assert worst < 1e-9


def test_the_batch_reports_the_scalar_cars_degraded_mode():
    """scensim #198: debug's degraded_esc_off, degraded_tc_off and degraded_abs_off_<i> are the
    scalar Ecu.debug["degraded"] of each slot, every step."""
    params, kinds, runs = E.make_runs(8, 400, seed=17)
    runs = E.channel_faults(runs, seed=17, share=0.02)
    b, cars = batch_and_cars("rear_open", params)
    for c in cars:
        c.reset()
    b.reset_batch(np.ones(8, bool))
    seen = 0
    for reqs, sens, resets, dt in runs:
        if resets.any():
            b.reset_batch(resets)
            for c, r in zip(cars, resets):
                if r:
                    c.reset()
        b.step_batch(B.commands_to_batch("autoware", reqs), B.sensors_to_batch(sens), dt)
        for i, (c, q, s) in enumerate(zip(cars, reqs, sens)):
            c.step(q, s, dt)
            d = {k: c.debug["degraded"][k] for k in ("esc_off", "tc_off", "abs_off")}
            got = {"esc_off": bool(b.debug["degraded_esc_off"][i]),
                   "tc_off": bool(b.debug["degraded_tc_off"][i]),
                   "abs_off": tuple(bool(b.debug[f"degraded_abs_off_{j}"][i]) for j in range(4))}
            assert got == d, (i, got, d)
            seen += d["esc_off"]
    assert seen > 50


# --- scensim #196: actuator faults, per slot -----------------------------------------------------

def _faulted_runs(n, steps, seed, steer=False):
    params, kinds, runs = E.make_runs(n, steps, seed=seed, steer=steer)
    faults, onsets = E.actuator_faults(n, steps, seed=seed)
    held = sum(1 for row in faults for f in row if f is not None)
    assert held > n * steps // 20                                   # the windows did land
    firsts = [o[0] for o in onsets if o]
    assert len(set(firsts)) > n // 2                                # at each slot's own steps
    return params, runs, faults


@pytest.mark.parametrize("config", ["rear_open", "front_open", "all_open_static"])
def test_a_slot_with_actuator_faults_is_its_scalar_car(config):
    params, runs, faults = _faulted_runs(N, STEPS, seed=21)
    b, cars = batch_and_cars(config, params)
    worst = E.compare(b, cars, runs, rtol=None if EXACT else 1e-12, faults=faults)
    assert worst == 0.0 or not EXACT


def test_a_car_that_steers_with_actuator_faults_is_its_scalar_car_within_the_trig_tolerance():
    params, runs, faults = _faulted_runs(21, STEPS, seed=23, steer=True)
    b, cars = batch_and_cars("rear_open", params)
    worst = E.compare(b, cars, runs, rtol=RTOL, atol=1e-9, faults=faults)
    assert worst < 1e-12


@pytest.mark.parametrize("powertrain", ["ev", "ideal"])
def test_a_loop_batch_passes_each_slot_its_faults(powertrain):
    from sim_vehicle_ecu import component as comp
    params, runs, faults = _faulted_runs(8, 600, seed=25, steer=True)
    cls = comp.Ev if powertrain == "ev" else comp.Ideal
    loop = B.LoopBatch([cls(MODEL3, p) for p in params], powertrain)
    cars = [Ecu(Calibration.from_spec(MODEL3, {**p, "powertrain": powertrain}))
            for p in params]
    worst = E.compare(loop, cars, runs, rtol=None, faults=faults, state=False)
    assert worst == 0.0


def test_no_faults_and_all_healthy_faults_are_the_batch_without_them():
    params, kinds, runs = E.make_runs(N, 600, seed=27, steer=True)
    a, _ = batch_and_cars("rear_open", params)
    b, _ = batch_and_cars("rear_open", params)
    a.reset_batch(np.ones(N, bool))
    b.reset_batch(np.ones(N, bool))
    healthy = B.faults_to_batch([None] * N)
    for reqs, sens, resets, dt in runs:
        if resets.any():
            a.reset_batch(resets)
            b.reset_batch(resets)
        cmd, sen = B.commands_to_batch("autoware", reqs), B.sensors_to_batch(sens)
        x = a.step_batch(cmd, sen, dt)
        y = b.step_batch(cmd, sen, dt, faults=healthy)
        for f in ("drive", "brake", "tire_angle"):
            assert E._bits(x[f]) == E._bits(y[f])


def test_the_batch_reports_the_scalar_cars_actuator_degraded_mode():
    params, runs, faults = _faulted_runs(8, 600, seed=29)
    runs = E.channel_faults(runs, seed=29, share=0.01)
    b, cars = batch_and_cars("rear_open", params)
    for c in cars:
        c.reset()
    b.reset_batch(np.ones(8, bool))
    seen = {}
    keys = ("esc_off", "tc_off", "brake_loss", "drive_loss", "drive_stuck", "steer_fault")
    for (reqs, sens, resets, dt), fk in zip(runs, faults):
        if resets.any():
            b.reset_batch(resets)
            for c, r in zip(cars, resets):
                if r:
                    c.reset()
        b.step_batch(B.commands_to_batch("autoware", reqs), B.sensors_to_batch(sens), dt,
                     faults=B.faults_to_batch(fk))
        for i, (c, q, s) in enumerate(zip(cars, reqs, sens)):
            c.step(q, s, dt, faults=fk[i])
            d = c.debug["degraded"]
            got = {k: bool(b.debug[f"degraded_{k}"][i]) for k in keys}
            got["abs_off"] = tuple(bool(b.debug[f"degraded_abs_off_{j}"][i]) for j in range(4))
            assert got == d, (i, got, d)
            for k in keys:
                seen[k] = seen.get(k, 0) + d[k]
    assert all(seen[k] > 20 for k in keys), seen


def test_the_faults_dict_carries_each_slots_faults_and_back():
    from sim_vehicle_ecu.signals import ActuatorFaults
    fs = [None, ActuatorFaults(drive_factor=0.25, steer_hold=True),
          ActuatorFaults(brake_factor=(1.0, 0.5, 0.0, 1.0), drive_hold=True,
                         steer_rate_factor=0.3)]
    a = B.faults_to_batch(fs)
    assert a["drive_factor"].tolist() == [1.0, 0.25, 1.0]
    assert a["drive_hold"].tolist() == [False, False, True]
    assert a["brake_factor"].tolist() == [[1.0] * 4, [1.0] * 4, [1.0, 0.5, 0.0, 1.0]]
    assert a["steer_hold"].tolist() == [False, True, False]
    assert a["steer_rate_factor"].tolist() == [1.0, 1.0, 0.3]
    back = B.batch_to_faults(a, 3)
    assert back[0] == ActuatorFaults() and back[1:] == fs[1:]
    # a key left out: no fault of that kind in any slot
    assert B.batch_to_faults({"drive_factor": np.array([0.5, 1.0])}, 2) == [
        ActuatorFaults(drive_factor=0.5), ActuatorFaults()]


@pytest.mark.parametrize("key, value", [
    ("drive_factor", [1.0, 1.5]), ("drive_factor", [np.nan, 1.0]),
    ("brake_factor", [[1.0] * 4, [1.0, 1.0, -0.5, 1.0]]),
    ("steer_rate_factor", [0.0, 1.0]), ("steer_rate_factor", [1.0, np.inf]),
])
def test_the_batch_refuses_a_fault_out_of_range_by_name(key, value):
    b = B.load_batch("ev", MODEL3, None, [0, 1])
    b.reset_batch(np.ones(2, bool))
    cmd = B.commands_to_batch("autoware", [Request(), Request()])
    sen = B.sensors_to_batch([None, None])
    with pytest.raises(ValueError, match=key):
        b.step_batch(cmd, sen, 1 / 240, faults={key: np.array(value)})
    loop = B.LoopBatch([Ecu_component() for _ in range(2)], "ev")
    with pytest.raises(ValueError, match=key):
        loop.step_batch(cmd, sen, 1 / 240, faults={key: np.array(value)})


def Ecu_component():
    from sim_vehicle_ecu import component as comp
    return comp.Ev(MODEL3)


@pytest.mark.parametrize("device", _devices())
def test_torch_equals_numpy_bit_for_bit_with_actuator_faults(device):
    torch = _torch()
    n = 16
    params, runs, faults = _faulted_runs(n, 600, seed=31, steer=True)
    per = [{**E.CONFIGS["rear_open"], **p} for p in params]
    a = B.load_batch("ev", MODEL3, per, list(range(n)))
    t = B.load_batch("ev", MODEL3, per, list(range(n)), array_api="torch", device=device)
    a.reset_batch(np.ones(n, bool))
    t.reset_batch(torch.ones(n, dtype=torch.bool, device=device))
    for (reqs, sens, resets, dt), fk in zip(runs, faults):
        if resets.any():
            a.reset_batch(resets)
            t.reset_batch(torch.as_tensor(resets, device=device))
        c, s, f = (B.commands_to_batch("autoware", reqs), B.sensors_to_batch(sens),
                   B.faults_to_batch(fk))
        x = a.step_batch(c, s, dt, faults=f)
        y = t.step_batch(_to(c, device), _to(s, device), dt, faults=_to(f, device))
        for k in ("drive", "brake", "tire_angle"):
            assert _bits_t(x[k]) == _bits_t(y[k]), k
