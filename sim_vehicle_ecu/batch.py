"""The batched form of a control component: N cars (slots) stepped at once on arrays (scensim
roadmap 092 S3; docs/design/components-and-stages.md in scensim, section 2.6).

    batch = load_batch("ev", vehicle, params, seeds=[1, 2, 3])
    batch.reset_batch(np.ones(3, bool))
    act = batch.step_batch(commands, sensors, dt)   # dicts of arrays, slot-major

The arrays are the scalar NamedTuples' fields, struct of arrays, slot first:

- commands, by `commands` type: `autoware` {acceleration, velocity, tire_angle, gear}, `ackermann`
  {speed, acceleration, jerk, steering_angle, steering_angle_velocity, age}, `vesc` {motor (int:
  index into MOTOR_MODES, -1 none), value, servo (NaN: none), age}; each [N], with `valid` [N]
  (False where the scalar form gets None: `autoware` before its first command).
- sensors: {wheel_speeds [N, 4], yaw_rate, accel_x, accel_y [N], valid [N] (False where the
  scalar form gets None: the first step after a reset), optionally valid_wheels [N, 4] and
  valid_imu [N] (scensim #198: one channel missing, a sensor fault; False where the scalar
  form's wheel speed, or its yaw rate and accelerations, are None; absent: all there in a valid
  slot), truth {name: [N] or [N, k]}, declared
  names only, and truth_valid {name: [N]}: False where that slot's reading lacks the name (the
  scalar form's truth dict without it), its values then zeros that are not a reading}.
- actuation: {drive [N, 4], brake [N, 4], tire_angle [N], telemetry {key: [N]} (optional)}.
- faults (scensim #196; `step_batch(..., faults=None)`, a component that takes them: `ev`,
  `ideal`): {drive_factor [N], drive_hold [N] bool, brake_factor [N, 4], steer_hold [N] bool,
  steer_rate_factor [N]}, slot i's `signals.ActuatorFaults`; a key left out: no fault of that
  kind in any slot. A factor out of range or not finite is a ValueError naming the key.
- `dt` is one float: one world step for every slot. Slot i's seed is `seeds[i]`, the seed a
  single component for that car would get.

A component without a batched form runs as `LoopBatch`: N instances, each stepped by `step`.
It is correct and slow, and says so (`vectorised = False`, `loop_of`); `require_vectorised`
refuses it by name for an executor that needs throughput. A component with one declares
`batch = <class>` (constructed as `cls(vehicle, params, seeds)`); `ScalarOf` makes its scalar
form from it, so the two cannot drift.

Bit for bit: a batched form equals N scalar steps exactly only when both compute with + - * /,
sqrt, min/max/clip, where and comparisons, elementwise. Two things break it in the last bit:
numpy's exp, log, tanh and atan2 (its own vector kernels, not Python's `math`), and reductions:
np.sum and np.mean add pairwise, ((a + b) + (c + d)), a scalar loop adds ((a + b) + c) + d, and
Python 3.12's built-in sum() of floats is compensated (Neumaier), unlike 3.10's, so it differs
from both. A reduction (a sum, a mean, a dot over the four wheels) is written out in one order
in both forms, not np.sum and not sum(). A batched form that needs either says so.

Array namespaces (`array_api`; scensim 092 K2.2c): a batch class declares the namespaces it
computes in, "numpy" (the reference) or a tuple with "torch", written once over
sim_vehicle_ecu.xp. `load_batch(..., array_api="torch", device="cuda")` builds it on torch on
that device: its commands and sensors come in, and its actuation goes out, as tensors there,
so a batch on a GPU never leaves it; `checked_batch` checks tensors on their device with one
value brought to the host. Elementwise IEEE arithmetic one op at a time makes the torch batch
equal the numpy one bit for bit, on the CPU and on a GPU (roboracer_vesc's test_torch.py).

numpy is imported here only: the scalar package stays the standard library.
"""
import math

import numpy as np

from . import component as comp
from . import signals

COMMAND_FIELDS = {
    "autoware": ("acceleration", "velocity", "tire_angle", "gear"),
    "ackermann": ("speed", "acceleration", "jerk", "steering_angle", "steering_angle_velocity",
                  "age"),
    "vesc": ("motor", "value", "servo", "age"),
}
SENSOR_FIELDS = ("wheel_speeds", "yaw_rate", "accel_x", "accel_y")
ACTUATION_FIELDS = ("drive", "brake", "tire_angle")
DTYPE = np.float64
# each declared truth input's width (component.TRUTH_INPUTS); None: one value per slot
TRUTH_WIDTH = {"pose": 3, "yaw": None, "velocity": 2, "speed": None, "yaw_rate": None,
               "wheel_slip": 4, "sideslip": None}


class BatchError(comp.ComponentError):
    """A batch that cannot be built, or arrays of the wrong shape; the message names the field."""


# --- conversions: scalar NamedTuples <-> arrays ---------------------------------------------

def commands_to_batch(kind, commands):
    """A list of scalar commands (None allowed for `autoware`) as the batch's dict."""
    n = len(commands)
    out = {f: np.zeros(n, dtype=np.int64 if f in ("gear", "motor") else DTYPE)
           for f in COMMAND_FIELDS[kind]}
    out["valid"] = np.array([c is not None for c in commands], dtype=bool)
    for i, c in enumerate(commands):
        if c is None:
            continue
        for f in COMMAND_FIELDS[kind]:
            v = getattr(c, f)
            if kind == "vesc" and f == "motor":
                v = -1 if v is None else signals.MOTOR_MODES.index(v)
            elif kind == "vesc" and f == "servo":
                v = math.nan if v is None else v
            out[f][i] = v
    return out


def batch_to_commands(kind, arrays):
    """The batch's commands as N scalar ones (None where `valid` is False)."""
    cls = getattr(signals, comp.COMMAND_TYPES[kind])
    valid = arrays.get("valid")
    n = len(next(iter(arrays[f] for f in COMMAND_FIELDS[kind])))
    out = []
    for i in range(n):
        if valid is not None and not valid[i]:
            out.append(None)
            continue
        kw = {}
        for f in COMMAND_FIELDS[kind]:
            v = arrays[f][i]
            if kind == "vesc" and f == "motor":
                v = None if int(v) < 0 else signals.MOTOR_MODES[int(v)]
            elif kind == "vesc" and f == "servo":
                v = None if math.isnan(v) else float(v)
            elif f in ("gear",):
                v = int(v)
            else:
                v = float(v)
            kw[f] = v
        out.append(cls(**kw))
    return out


FAULT_FIELDS = ("drive_factor", "drive_hold", "brake_factor", "steer_hold", "steer_rate_factor")


def faults_to_batch(faults):
    """A list of scalar `ActuatorFaults` (None: none) as the batch's faults dict (scensim #196)."""
    fs = [f if f is not None else signals.NO_FAULTS for f in faults]
    return {"drive_factor": np.array([f.drive_factor for f in fs], DTYPE),
            "drive_hold": np.array([f.drive_hold for f in fs], bool),
            "brake_factor": np.array([f.brake_factor for f in fs], DTYPE).reshape(len(fs), 4),
            "steer_hold": np.array([f.steer_hold for f in fs], bool),
            "steer_rate_factor": np.array([f.steer_rate_factor for f in fs], DTYPE)}


def batch_to_faults(arrays, n):
    """The batch's faults dict as N scalar `ActuatorFaults` (a ValueError names a key out of
    range); a key left out is no fault of that kind."""
    unknown = sorted(set(arrays) - set(FAULT_FIELDS))
    if unknown:
        raise BatchError(f"faults: unknown keys {unknown} (known: {', '.join(FAULT_FIELDS)})")
    a = {k: np.asarray(v) for k, v in arrays.items()}
    for k, v in a.items():
        want = (n, 4) if k == "brake_factor" else (n,)
        if v.shape != want:
            raise BatchError(f"faults: {k}: shape {v.shape}, not {want}")
    out = []
    for i in range(n):
        kw = {}
        for k, v in a.items():
            if k == "brake_factor":
                kw[k] = tuple(float(x) for x in v[i])
            elif k in ("drive_hold", "steer_hold"):
                kw[k] = bool(v[i])
            else:
                kw[k] = float(v[i])
        out.append(signals.ActuatorFaults(**kw))
    return out


def sensors_to_batch(sensors, truth_names=()):
    n = len(sensors)
    out = {"wheel_speeds": np.zeros((n, 4), DTYPE), "yaw_rate": np.zeros(n, DTYPE),
           "accel_x": np.zeros(n, DTYPE), "accel_y": np.zeros(n, DTYPE),
           "valid": np.array([s is not None for s in sensors], dtype=bool)}
    # every declared input has its array, valid slots or not (a slot without a reading: zeros)
    truth = {name: np.zeros((n, TRUTH_WIDTH[name]) if TRUTH_WIDTH[name] else n, DTYPE)
             for name in truth_names}
    have = {name: np.zeros(n, bool) for name in truth_names}
    # one channel missing (scensim #198): valid_wheels [N, 4] and valid_imu [N], only when some
    # slot has one; absent, every channel of a valid slot is there
    partial = any(s is not None and (None in s.wheel_speeds or s.yaw_rate is None)
                  for s in sensors)
    if partial:
        out["valid_wheels"] = np.zeros((n, 4), bool)
        out["valid_imu"] = np.zeros(n, bool)
    for i, s in enumerate(sensors):
        if s is None:
            continue
        out["wheel_speeds"][i] = [0.0 if w is None else w for w in s.wheel_speeds]
        if s.yaw_rate is not None:
            out["yaw_rate"][i], out["accel_x"][i], out["accel_y"][i] = (s.yaw_rate, s.accel_x,
                                                                        s.accel_y)
        if partial:
            out["valid_wheels"][i] = [w is not None for w in s.wheel_speeds]
            out["valid_imu"][i] = s.yaw_rate is not None
        for name in truth_names:
            if name in (s.truth or {}):   # a reading not available yet: absent, as for the scalar
                truth[name][i] = s.truth[name]
                have[name][i] = True
    if truth_names:
        out["truth"], out["truth_valid"] = truth, have
    return out


def batch_to_sensors(arrays, truth_names=()):
    out = []
    for i in range(len(arrays["yaw_rate"])):
        if not arrays["valid"][i]:
            out.append(None)
            continue
        truth = None
        if truth_names:
            truth = {}
            have = arrays.get("truth_valid") or {}
            for name in truth_names:
                if name in have and not have[name][i]:
                    continue
                v = arrays["truth"][name][i]
                truth[name] = tuple(float(x) for x in v) if np.ndim(v) else float(v)
        vw = arrays.get("valid_wheels")
        vi = arrays.get("valid_imu")
        wheels = tuple(float(x) if vw is None or vw[i][j] else None
                       for j, x in enumerate(arrays["wheel_speeds"][i]))
        imu = vi is None or bool(vi[i])
        out.append(signals.Sensors(wheels,
                                   float(arrays["yaw_rate"][i]) if imu else None,
                                   float(arrays["accel_x"][i]) if imu else None,
                                   float(arrays["accel_y"][i]) if imu else None, truth))
    return out


def actuations_to_batch(acts):
    out = {"drive": np.array([a.drive for a in acts], DTYPE).reshape(len(acts), 4),
           "brake": np.array([a.brake for a in acts], DTYPE).reshape(len(acts), 4),
           "tire_angle": np.array([a.tire_angle for a in acts], DTYPE)}
    tel = [a.telemetry for a in acts]
    if any(t is not None for t in tel):
        none = [i for i, t in enumerate(tel) if t is None]
        if none:
            raise BatchError(f"telemetry: slots {', '.join(map(str, none))} report none, the "
                             "others do (a component reports it in every slot or none)")
        keys = [tuple(sorted(t)) for t in tel]
        if len(set(keys)) != 1:
            odd = [i for i, k in enumerate(keys) if k != keys[0]]
            raise BatchError(f"telemetry: slots {', '.join(map(str, odd))} report keys "
                             f"{sorted(set(keys[odd[0]]))}, slot 0 {sorted(set(keys[0]))}")
        out["telemetry"] = {k: np.array([t[k] for t in tel]) for k in keys[0]}
    return out


def batch_to_actuations(arrays):
    tel = arrays.get("telemetry")
    out = []
    for i in range(len(arrays["tire_angle"])):
        t = None if tel is None else {k: v[i].item() for k, v in tel.items()}
        out.append(signals.Actuation(tuple(float(x) for x in arrays["drive"][i]),
                                     tuple(float(x) for x in arrays["brake"][i]),
                                     float(arrays["tire_angle"][i]), t))
    return out


# --- checks ---------------------------------------------------------------------------------

def checked_batch(act, n, name="component"):
    """The actuation arrays, or BatchError naming the field: shape, finiteness, brake >= 0.
    Torch tensors (a batch on array_api "torch") are checked on their device, with one value
    brought to the host for the whole check."""
    if not isinstance(act, dict):
        raise BatchError(f"{name}: step_batch() returned {type(act).__name__}, not a dict of "
                         f"arrays ({', '.join(ACTUATION_FIELDS)})")
    if _is_torch(act.get("drive")):
        return _checked_torch(act, n, name)
    want = {"drive": (n, 4), "brake": (n, 4), "tire_angle": (n,)}
    for f, shape in want.items():
        a = act.get(f)
        if not isinstance(a, np.ndarray) or a.shape != shape:
            raise BatchError(f"{name}: actuation {f}: shape "
                             f"{getattr(a, 'shape', type(a).__name__)}, not {shape}")
        if not np.all(np.isfinite(a)):
            bad = np.argwhere(~np.isfinite(a))[0][0]
            raise BatchError(f"{name}: actuation {f}: not finite in slot {bad}")
    if np.any(act["brake"] < 0):
        bad = int(np.argwhere(act["brake"] < 0)[0][0])
        raise BatchError(f"{name}: actuation brake: negative in slot {bad}")
    for k, v in (act.get("telemetry") or {}).items():
        if np.shape(v)[:1] != (n,):
            raise BatchError(f"{name}: telemetry {k}: {np.shape(v)[:1]} slots, not {n}")
    return act


def _is_torch(a):
    t = type(a)
    return t.__module__.startswith("torch") and t.__name__ == "Tensor"


def _checked_torch(act, n, name):
    import torch
    want = {"drive": (n, 4), "brake": (n, 4), "tire_angle": (n,)}
    for f, shape in want.items():
        a = act.get(f)
        if not _is_torch(a) or tuple(a.shape) != shape:
            raise BatchError(f"{name}: actuation {f}: shape "
                             f"{tuple(getattr(a, 'shape', ())) or type(a).__name__}, not {shape}")
    ok = (torch.isfinite(act["drive"]).all() & torch.isfinite(act["brake"]).all()
          & torch.isfinite(act["tire_angle"]).all() & (act["brake"] >= 0).all())
    if not bool(ok):     # the one sync; on a failure, name it as the numpy check does
        host = {f: act[f].detach().cpu().numpy() for f in want}
        checked_batch(dict(act, **host), n, name)
    for k, v in (act.get("telemetry") or {}).items():
        if tuple(v.shape)[:1] != (n,):
            raise BatchError(f"{name}: telemetry {k}: {tuple(v.shape)[:1]} slots, not {n}")
    return act


def require_vectorised(batch, name=None):
    """Refuse a batch that loops scalar steps, for an executor that needs throughput."""
    if not getattr(batch, "vectorised", False):
        raise BatchError(f"{name or getattr(batch, 'loop_of', 'component')}: has no batched "
                         "form (it runs as LoopBatch, one step per slot); fix: give the "
                         "component a `batch` class (sim_vehicle_ecu.batch), or run it on "
                         "seats")
    return batch


# --- the forms ------------------------------------------------------------------------------

class LoopBatch:
    """N scalar components as one batch: correct, one Python step per slot, flagged."""

    vectorised = False
    array_api = "numpy"
    dtype = DTYPE

    def __init__(self, components, name="component"):
        if not components:
            raise BatchError(f"{name}: a batch of no slots")
        self.components = list(components)
        first = self.components[0]
        self.commands = first.commands
        self.truth = tuple(getattr(first, "truth", ()))
        self.driven = getattr(first, "driven", (True,) * 4)
        self.n, self.loop_of = len(self.components), name

    def reset_batch(self, mask):
        for c, m in zip(self.components, _mask(mask, self.n)):
            if m:
                c.reset()

    def step_batch(self, commands, sensors, dt, faults=None):
        """`faults` (scensim #196): the batch's faults dict, each slot's handed to its
        component's `step` as `faults=` (None: the argument left out, as for a component that
        takes none)."""
        cmds = batch_to_commands(self.commands, commands)
        sens = batch_to_sensors(sensors, self.truth)
        if faults is None:
            acts = [comp.checked(c.step(cmd, s, dt), f"{self.loop_of} slot {i}")
                    for i, (c, cmd, s) in enumerate(zip(self.components, cmds, sens))]
        else:
            fs = batch_to_faults(faults, self.n)
            acts = [comp.checked(c.step(cmd, s, dt, faults=f), f"{self.loop_of} slot {i}")
                    for i, (c, cmd, s, f) in enumerate(zip(self.components, cmds, sens, fs))]
        return actuations_to_batch(acts)


class ScalarOf:
    """The scalar component of a batched one: `step` is `step_batch` at N = 1, so the two forms
    are one code. A component author writes the batch class and declares
    `class MyCar(ScalarOf): batch = MyCarBatch`."""

    batch = None

    def __init__(self, vehicle, params=None, seed=0):
        if self.batch is None:
            raise BatchError(f"{type(self).__name__}: ScalarOf needs `batch = <class>`")
        self._b = self.batch(vehicle, dict(params or {}), [int(seed)])
        self.commands = self._b.commands
        self.truth = tuple(getattr(self._b, "truth", ()))
        self.driven = getattr(self._b, "driven", (True,) * 4)

    def reset(self):
        self._b.reset_batch(np.ones(1, bool))

    def step(self, command, sensors, dt):
        act = self._b.step_batch(commands_to_batch(self.commands, [command]),
                                 sensors_to_batch([sensors], self.truth), dt)
        return batch_to_actuations(act)[0]


def _mask(mask, n):
    m = np.asarray(mask, dtype=bool)
    if m.shape != (n,):
        raise BatchError(f"reset_batch: a mask of shape {m.shape}, not ({n},)")
    return m


def slot_params(params, n, name="component"):
    """`params` as load_batch takes it, made one of: `(shared dict, None)` or `(None, list of N
    dicts)`. A list of N dicts is per slot; anything else is one dict for every slot."""
    if isinstance(params, (list, tuple)):
        if len(params) != n:
            raise BatchError(f"{name}: {len(params)} params dicts for {n} slots")
        return None, [dict(p or {}) for p in params]
    return dict(params or {}), None


def per_key(per_slot, name="component"):
    """N dicts as one dict of per-key values [N]: bools become a bool array, ints (every slot's
    an int) an int64 array, other numbers a float64 array. Any other value must be equal in
    every slot and is kept as is (a list, a string, a file name)."""
    keys = set(per_slot[0])
    odd = [i for i, p in enumerate(per_slot) if set(p) != keys]
    if odd:
        raise BatchError(f"{name}: slot {odd[0]}'s params have other keys "
                         f"({sorted(set(per_slot[odd[0]]) ^ keys)}) than slot 0's")
    out = {}
    for k in sorted(keys):
        vals = [p[k] for p in per_slot]
        if all(isinstance(v, bool) for v in vals):
            out[k] = np.array(vals, dtype=bool)
        elif all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
            out[k] = np.array(vals, dtype=np.int64)
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            out[k] = np.array(vals, dtype=DTYPE)
        elif _all_equal(vals):
            out[k] = vals[0]
        else:
            raise BatchError(f"{name}: param {k!r} differs across slots and is not a number "
                             "(only numbers vary per slot)")
    return out


def _all_equal(vals):
    try:
        return all(bool(v == vals[0]) for v in vals)
    except (TypeError, ValueError):   # an array value (ambiguous truth), an odd __eq__
        return False


def load_batch(name, vehicle, params=None, seeds=(0,), base=None, array_api="numpy",
               device=None):
    """N slots of the component `name`, one per seed: its `batch` class when it has one
    (vectorised), else a LoopBatch of N instances (`fmu`: N instances of the one unit, its
    canBeInstantiatedOnlyOncePerProcess refused as for two cars).

    `array_api` ("numpy", "torch") and `device`: the namespace its arrays are in
    (sim_vehicle_ecu.xp; K2.2c). Another than numpy needs a batch class that declares it in its
    `array_api`, built as `cls(vehicle, params, seeds, xp=<namespace>)`; its commands and
    sensors come in, and its actuation goes out, as that namespace's arrays on that device.

    `params`: one dict for every slot, or a list of N dicts, slot i's (per-slot calibration: a
    sample varying the car, a fit's candidates). A LoopBatch builds instance i from dict i. A
    batch class that declares `per_slot_params = True` always gets one dict of per-key arrays
    [N] (`per_key`; a shared dict as N equal slots), so it has one code path; one that does
    not gets the shared dict, and per-slot params are refused for it by name."""
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise BatchError(f"{name}: a batch of no slots")
    shared, per_slot = slot_params(params, len(seeds), getattr(name, "__name__", name))
    given = isinstance(name, type)   # a class (a test's, a host's own) rather than a name
    cls = name if given else comp.resolve(name)
    name = cls.__name__ if given else name
    bcls = getattr(cls, "batch", None)
    if array_api != "numpy":
        from . import xp as xpmod
        if bcls is None or not xpmod.supports(bcls, array_api):
            raise BatchError(f"{name}: no batched form on array_api {array_api!r} (its "
                             f"`array_api` is {getattr(bcls, 'array_api', 'numpy')!r}); fix: "
                             "write its batch class over sim_vehicle_ecu.xp and declare it, or "
                             "run it on numpy")
    if bcls is not None:
        if getattr(bcls, "per_slot_params", False):
            shared = per_key(per_slot if per_slot is not None else [shared] * len(seeds), name)
        elif per_slot is not None:
            raise BatchError(f"{name}: per-slot params, but its batch class does not take "
                             "them (per_slot_params); fix: declare it and read params as "
                             "arrays [N], or give one dict")
        try:
            if array_api != "numpy":
                b = bcls(vehicle, shared, seeds, xp=xpmod.namespace(array_api, device))
            else:
                b = bcls(vehicle, shared, seeds)
        except comp.ComponentError:
            raise
        except Exception as e:  # noqa: BLE001
            raise BatchError(f"control component {name!r}'s batch refused its car or params: "
                             f"{type(e).__name__}: {e}") from e
        b.n = len(seeds)
        b.vectorised = getattr(b, "vectorised", True)
        b.array_api_in_use = array_api
        return check_batch(b, name)
    each = per_slot if per_slot is not None else [shared] * len(seeds)
    if given:
        return LoopBatch([comp.check(cls(vehicle, dict(p), s), name)
                          for p, s in zip(each, seeds)], name)
    return LoopBatch([comp.load(name, vehicle, p, s, base) for p, s in zip(each, seeds)], name)


def check_batch(b, name="component"):
    """Refuse an object that is not a batch (BatchError); returns it."""
    if getattr(b, "commands", None) not in comp.COMMANDS:
        raise BatchError(f"{name}: commands = {getattr(b, 'commands', None)!r}, not one of "
                         f"{', '.join(comp.COMMANDS)}")
    for m in ("reset_batch", "step_batch"):
        if not callable(getattr(b, m, None)):
            raise BatchError(f"{name}: no {m}()")
    truth = getattr(b, "truth", ())
    if not isinstance(truth, (tuple, list)) or any(t not in comp.TRUTH_INPUTS for t in truth):
        raise BatchError(f"{name}: truth = {truth!r}: a tuple of {', '.join(comp.TRUTH_INPUTS)}")
    return b


__all__ = ["ACTUATION_FIELDS", "BatchError", "COMMAND_FIELDS", "LoopBatch", "SENSOR_FIELDS",
           "ScalarOf", "actuations_to_batch", "batch_to_actuations", "batch_to_commands",
           "batch_to_sensors", "checked_batch", "commands_to_batch", "load_batch",
           "per_key", "require_vectorised", "sensors_to_batch", "slot_params"]
