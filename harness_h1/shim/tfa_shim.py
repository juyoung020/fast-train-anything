"""tfa shim: written into .tfa/units/<unit>/ by `tfa init --python-target`.

Data file for the tfa harness (the harness itself is Rust). It does four things:
  serve MOD:FN        JSONL protocol: one {"args": [...], "kwargs": {...}} per stdin line -> one encoded result per stdout line
  sampled(unit, n)    decorator that records up to n real calls' inputs during a real training run
  shadowed(old, new)  used by the `tfa enable` block when TFA_MODE=shadow: runs both, journals sampled inputs
  micro(**ms)         prints a TFA_MICRO line that `tfa bench --micro` aggregates (kernel/launch/sync/h2d/d2h ms)

Encoding: numpy/torch tensors -> {"$tensor": {"dtype", "shape", "b64"}} (raw little-endian bytes, bf16 as raw u16),
special floats -> {"$float": "nan"|"inf"|"-inf"|"-0"}, tuples -> {"$tuple": [...]}, bytes -> {"$bytes": b64},
exceptions -> {"$error": TypeName, "message": str}.
"""
import base64
import importlib
import json
import math
import os
import random
import sys

_DT = {"float64": "f64", "float32": "f32", "float16": "f16", "bfloat16": "bf16", "int64": "i64", "int32": "i32",
       "int16": "i16", "int8": "i8", "uint64": "u64", "uint32": "u32", "uint16": "u16", "uint8": "u8", "bool": "bool"}
_NP = {v: k for k, v in _DT.items()}


def _enc_float(x):
    if math.isnan(x):
        return {"$float": "nan"}
    if math.isinf(x):
        return {"$float": "inf" if x > 0 else "-inf"}
    if x == 0.0 and math.copysign(1.0, x) < 0:
        return {"$float": "-0"}
    return x


def encode(v):
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return _enc_float(v)
    if isinstance(v, (bytes, bytearray)):
        return {"$bytes": base64.b64encode(bytes(v)).decode()}
    if isinstance(v, tuple):
        return {"$tuple": [encode(x) for x in v]}
    if isinstance(v, list):
        return [encode(x) for x in v]
    if isinstance(v, dict):
        return {str(k): encode(x) for k, x in v.items()}
    mod = type(v).__module__
    if mod.startswith("torch"):
        import torch
        t = v.detach().to("cpu").contiguous()
        if t.dtype == torch.bfloat16:
            raw = t.view(torch.int16).numpy().astype("<i2").tobytes()
            return {"$tensor": {"dtype": "bf16", "shape": list(t.shape), "b64": base64.b64encode(raw).decode()}}
        v = t.numpy()
        mod = "numpy"
    if mod.startswith("numpy"):
        import numpy as np
        if isinstance(v, np.generic):
            return encode(v.item())
        a = np.ascontiguousarray(v)
        name = _DT.get(str(a.dtype))
        if name is None:
            return encode(a.tolist())
        raw = a.astype(a.dtype.newbyteorder("<")).tobytes()
        return {"$tensor": {"dtype": name, "shape": list(a.shape), "b64": base64.b64encode(raw).decode()}}
    if hasattr(v, "__dict__"):
        return {"$object": type(v).__name__, "fields": encode(vars(v))}
    return repr(v)


def decode(v):
    if isinstance(v, list):
        return [decode(x) for x in v]
    if isinstance(v, dict):
        if "$tensor" in v:
            import numpy as np
            t = v["$tensor"]
            shape = tuple(t["shape"])
            if t["dtype"] == "bf16":
                raw = np.frombuffer(base64.b64decode(t["b64"]), dtype="<u2").astype(np.uint32) << 16
                return raw.view(np.float32).reshape(shape).copy()
            dt = np.dtype(_NP[t["dtype"]]).newbyteorder("<")
            if "b64" in t:
                return np.frombuffer(base64.b64decode(t["b64"]), dtype=dt).reshape(shape).copy()
            return np.array([float(x) if isinstance(x, str) else x for x in t["data"]], dtype=dt).reshape(shape)
        if "$float" in v:
            return {"nan": math.nan, "inf": math.inf, "-inf": -math.inf, "-0": -0.0}[v["$float"]]
        if "$tuple" in v:
            return tuple(decode(x) for x in v["$tuple"])
        if "$bytes" in v:
            return base64.b64decode(v["$bytes"])
        return {k: decode(x) for k, x in v.items()}
    return v


def _load(spec):
    mod, fn = spec.split(":")
    sys.path.insert(0, os.getcwd())
    obj = importlib.import_module(mod)
    for part in fn.split("."):
        obj = getattr(obj, part)
    return obj


def _call(fn, line):
    req = decode(json.loads(line))
    if isinstance(req, dict) and ("args" in req or "kwargs" in req):
        args, kwargs = req.get("args", []), req.get("kwargs", {})
    else:
        args, kwargs = [req], {}
    try:
        return encode(fn(*args, **kwargs))
    except Exception as e:  # recorded behaviour, compared by type
        return {"$error": type(e).__name__, "message": str(e)}


def serve(spec):
    seed = os.environ.get("TFA_SEED")
    if seed is not None:
        random.seed(int(seed))
        try:
            import numpy as np
            np.random.seed(int(seed))
        except ImportError:
            pass
    fn = _load(spec)
    out = sys.stdout
    sys.stdout = sys.stderr  # stray prints must not corrupt the protocol
    for line in sys.stdin:
        if not line.strip():
            continue
        out.write(json.dumps(_call(fn, line), allow_nan=False) + "\n")
        out.flush()


def _encode_call(args, kwargs):
    return json.dumps({"args": encode(list(args)), "kwargs": encode(dict(kwargs))}, allow_nan=False)


def sampled(unit, n=500, every=1, path=None):
    """Decorator: record the inputs of up to n real calls (every k-th) into .tfa/units/<unit>/inputs.jsonl."""
    path = path or os.path.join(".tfa", "units", unit, "inputs.jsonl")
    state = {"seen": 0, "kept": 0}

    def wrap(fn):
        def inner(*args, **kwargs):
            if state["kept"] < n and state["seen"] % every == 0:
                try:
                    with open(path, "a", encoding="utf-8") as f:
                        f.write(_encode_call(args, kwargs) + "\n")
                    state["kept"] += 1
                except Exception:
                    pass
            state["seen"] += 1
            return fn(*args, **kwargs)
        return inner
    return wrap


def shadowed(old, new, journal, sample=0.01):
    """TFA_MODE=shadow: answer with the ORIGINAL, also run the new one on a sample and journal the inputs."""
    def inner(*args, **kwargs):
        res = old(*args, **kwargs)
        if random.random() < sample:
            try:
                new(*args, **kwargs)
                with open(journal, "a", encoding="utf-8") as f:
                    f.write(_encode_call(args, kwargs) + "\n")
            except Exception as e:
                with open(journal, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"input": json.loads(_encode_call(args, kwargs)), "candidate_error": repr(e)}) + "\n")
        return res
    return inner


def micro(**ms):
    """Print one TFA_MICRO line, e.g. micro(kernel_ms=1.2, launch_ms=0.1, sync_ms=0.05, h2d_ms=0.3).
    Measure GPU parts with CUDA events and synchronize before reading them."""
    print("TFA_MICRO " + " ".join(f"{k}={float(v)}" for k, v in ms.items()), flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "serve":
        serve(sys.argv[2])
    else:
        print(__doc__)
        sys.exit(2)
