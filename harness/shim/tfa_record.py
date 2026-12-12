#!/usr/bin/env python3
"""tfa_record.py - one-run recorder of a Python RL/sim reference (native-rebuild Task C1).

    python tfa_record.py --out .tfa/baseline --k 64 [--steps-file F] [--driver NAME] -- python train.py --seed 0 ...

Runs the reference in-process. During the recording phase (the first k training steps) it records:
  spec.yaml                  state, rng_sites, step_fns, hyperparameters, problem_size, dims, ...
  truth/seed<S>.safetensors  boundary tensors of every step function: <fn>/in/<arg>@<call>, <fn>/out/<pos>@<call>
  rng/seed<S>.safetensors    draws per RNG site: <calling fn>.<method>@<call of the calling fn>
  truth/calls.pkl            call templates (constant args, object skeletons) used by tfa_replay.py
then writes truth/DONE, removes its hooks and keeps running the reference unmodified; every finished
training step appends "<seconds> record|measure step=<i>" to --steps-file (fta-prof --steps-file).

What it understands:
  arrays      numpy arrays and torch tensors (CPU or CUDA; stored as numpy, bf16 as f32)
  arguments   arrays, scalars, dicts, lists of arrays, user objects (self.<attr>...), torch nn.Module
              (<arg>.<param path>), torch optimizers (<arg>.state.<i>.<key>, <arg>.param_groups.<g>.<key>)
  RNG         numpy Generator / default_rng, numpy legacy global functions and RandomState, Python `random`
              (module functions and random.Random; choice/shuffle/sample/choices record indices), torch
              (rand/randn/randint/randperm/multinomial/normal/bernoulli/poisson/*_like and the in-place
              Tensor.uniform_/normal_/... used by nn.init)
  drivers     the training step. Function driver: the shallowest user function called repeatedly from the
              training loop that calls other array functions (CartPole PPO: train_iteration; SAC: env_step
              and its sibling train_step); step functions are the array functions it calls directly.
              Loop driver (`<fn>#L<line>`): when the training loop calls array functions directly (one big
              function, inline code between helper calls), one iteration of that loop is the training step,
              counted with sys.monitoring JUMP events; step functions are the array functions the loop body
              calls (and the children of the composite ones). The loop's array locals are recorded at every
              iteration end as <fn>#L<line>/out/<var>@<iteration>.
  failure     no training step found -> a clear message (stderr and <out>/record_error.json), no truth/DONE.

Replay modes (used by tfa_replay.py): --inject-rng FILE, --seed-override S, --perturb-ulp N, --stop-after-k.
Python >= 3.12 uses sys.monitoring (fast, loop drivers); older versions fall back to sys.setprofile.
"""
import argparse
import ast
import atexit
import dis
import importlib.util
import inspect
import io
import json
import math
import os
import pickle
import random
import re
import runpy
import sys
import textwrap
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------------------------------ safetensors
_ST = {"float64": "F64", "float32": "F32", "float16": "F16", "int64": "I64", "int32": "I32", "int16": "I16", "int8": "I8",
       "uint64": "U64", "uint32": "U32", "uint16": "U16", "uint8": "U8", "bool": "BOOL"}
_ST_INV = {v: np.dtype(k) for k, v in _ST.items()}
SPEC_DT = {"float64": "f64", "float32": "f32", "float16": "f16", "int64": "i64", "int32": "i32", "int16": "i16", "int8": "i8",
           "uint64": "u64", "uint32": "u32", "uint16": "u16", "uint8": "u8", "bool": "bool"}
# torch dtype -> numpy dtype name of the stored tensor (bf16 is stored as f32: exact)
_TORCH_NP = {"float64": "float64", "float32": "float32", "float16": "float16", "bfloat16": "float32", "int64": "int64",
             "int32": "int32", "int16": "int16", "int8": "int8", "uint8": "uint8", "bool": "bool"}


def _torch():
    return sys.modules.get("torch")


def is_tensor(v):
    t = _torch()
    return t is not None and isinstance(v, t.Tensor)


def _tdt(v):
    return _TORCH_NP.get(str(v.dtype).replace("torch.", ""))


def storable(a):
    if isinstance(a, np.ndarray):
        return a.dtype.name in _ST
    if is_tensor(a):
        return _tdt(a) is not None and a.layout == _torch().strided
    return False


def to_np(a):
    """numpy view/copy of an array or tensor (tensors: detached, on CPU, bf16 -> f32)."""
    if is_tensor(a):
        t = a.detach()
        if str(t.dtype) == "torch.bfloat16":
            t = t.float()
        t = t.cpu()
        if t.is_conj():
            t = t.resolve_conj()
        if t.is_neg():
            t = t.resolve_neg()
        return t.numpy()
    return np.asarray(a)


def dtype_name(a):
    return _tdt(a) if is_tensor(a) else a.dtype.name


def snap(a):
    return a.detach().clone() if is_tensor(a) else a.copy()


def changed(a, cp):
    if tuple(a.shape) != tuple(cp.shape):
        return True
    return not np.array_equal(to_np(a), to_np(cp), equal_nan=to_np(a).dtype.kind in "fc")


def tensor_meta(v):
    """what a replay needs to rebuild a tensor leaf: (torch dtype, device, requires_grad, is Parameter)"""
    t = _torch()
    return ("torch", str(v.dtype).replace("torch.", ""), str(v.device), bool(v.requires_grad), isinstance(v, t.nn.Parameter))


def from_np(a, meta):
    """numpy array -> the original kind of leaf (meta from tensor_meta, or None for numpy)."""
    if not meta or meta[0] != "torch":
        return a
    t = _torch()
    _, dt, dev, rg, param = meta
    x = t.as_tensor(np.array(a, copy=True)).to(dtype=getattr(t, dt), device=dev)
    if param:
        return t.nn.Parameter(x, requires_grad=rg)
    if rg and x.is_floating_point():
        x.requires_grad_(True)
    return x


def _le(a):
    a = np.asarray(to_np(a), order="C")  # keeps 0-d (ascontiguousarray would make it 1-d)
    if a.dtype.byteorder == ">":
        a = a.astype(a.dtype.newbyteorder("<"))
    return a


class Spill:
    """Append-only tensor store on disk; `write` assembles a safetensors file from a subset."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.f = open(path, "w+b")
        self.index = {}
        self.off = 0

    def add(self, name, a):
        a = _le(a)
        b = a.tobytes()
        self.f.seek(0, 2)
        self.f.write(b)
        self.index[name] = (_ST[a.dtype.name], list(a.shape), self.off, len(b))
        self.off += len(b)
        return len(b)

    def write(self, out, names, metadata=None):
        self.f.flush()
        hdr, off = {}, 0
        for n in names:
            dt, sh, _, ln = self.index[n]
            hdr[n] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + ln]}
            off += ln
        if metadata:
            hdr["__metadata__"] = {k: v if isinstance(v, str) else json.dumps(v) for k, v in metadata.items()}
        h = json.dumps(hdr, separators=(",", ":")).encode()
        h += b" " * ((8 - len(h) % 8) % 8)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        tmp = out + ".tmp"
        with open(tmp, "wb") as o:
            o.write(len(h).to_bytes(8, "little"))
            o.write(h)
            for n in names:
                _, _, s, ln = self.index[n]
                self.f.seek(s)
                left = ln
                while left:
                    chunk = self.f.read(min(left, 1 << 24))
                    o.write(chunk)
                    left -= len(chunk)
        os.replace(tmp, out)

    def close(self):
        try:
            self.f.close()
            os.remove(self.path)
        except OSError:
            pass


def write_st(out, tensors, metadata=None):
    """tensors: dict name -> ndarray (insertion order kept)."""
    sp = Spill(out + ".spill")
    try:
        for n, a in tensors.items():
            sp.add(n, a)
        sp.write(out, list(tensors), metadata)
    finally:
        sp.close()


class StFile:
    """Lazy safetensors reader."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            self.header = json.loads(f.read(n))
        self.base = 8 + n
        self.meta = self.header.pop("__metadata__", {}) or {}

    def names(self):
        return list(self.header)

    def __contains__(self, n):
        return n in self.header

    def get(self, n):
        h = self.header[n]
        s, e = h["data_offsets"]
        dt = _ST_INV[h["dtype"]].newbyteorder("<")
        cnt = (e - s) // dt.itemsize
        a = np.fromfile(self.path, dtype=dt, count=cnt, offset=self.base + s) if cnt else np.zeros(0, dt)
        return a.reshape(h["shape"]).astype(dt.newbyteorder("="))


# ------------------------------------------------------------------------------------------ RNG hub
RNG_PARAMS = {"random": ("size",), "uniform": ("low", "high", "size"), "normal": ("loc", "scale", "size"),
              "standard_normal": ("size",), "integers": ("low", "high", "size"), "permutation": ("x",), "shuffle": ("x",),
              "choice": ("a", "size", "replace", "p"), "exponential": ("scale", "size"), "gamma": ("shape", "scale", "size"),
              "beta": ("a", "b", "size"), "binomial": ("n", "p", "size"), "poisson": ("lam", "size"),
              "laplace": ("loc", "scale", "size"), "lognormal": ("mean", "sigma", "size"),
              "multivariate_normal": ("mean", "cov", "size"), "standard_exponential": ("size",),
              "standard_gamma": ("shape", "size"), "random_sample": ("size",), "rand": (), "randn": (),
              "randint": ("low", "high", "size"),
              # Python random
              "randrange": ("start", "stop", "step"), "gauss": ("mu", "sigma"), "normalvariate": ("mu", "sigma"),
              "expovariate": ("lambd",), "betavariate": ("alpha", "beta"), "gammavariate": ("alpha", "beta"),
              "lognormvariate": ("mu", "sigma"), "triangular": ("low", "high", "mode"), "vonmisesvariate": ("mu", "kappa"),
              "paretovariate": ("alpha",), "weibullvariate": ("alpha", "beta"), "getrandbits": ("k",),
              "binomialvariate": ("n", "p"),
              # torch
              "uniform_": ("from", "to"), "normal_": ("mean", "std"), "random_": ("from", "to"), "bernoulli_": ("p",),
              "exponential_": ("lambd",), "geometric_": ("p",), "cauchy_": ("median", "sigma"), "log_normal_": ("mean", "std"),
              "randperm": ("n",), "multinomial": ("input", "num_samples", "replacement")}
LEGACY = ["rand", "randn", "random", "random_sample", "uniform", "normal", "randint", "choice", "permutation", "shuffle",
          "standard_normal", "exponential", "poisson", "binomial", "gamma", "beta", "ranf", "sample", "random_integers",
          "laplace", "lognormal", "multivariate_normal", "standard_exponential", "standard_gamma", "bytes"]
PY_RANDOM = ["random", "uniform", "randint", "randrange", "gauss", "normalvariate", "expovariate", "betavariate",
             "gammavariate", "lognormvariate", "triangular", "vonmisesvariate", "paretovariate", "weibullvariate",
             "getrandbits", "binomialvariate"]
TORCH_FUNCS = ["rand", "randn", "randint", "randperm", "multinomial", "normal", "bernoulli", "poisson", "rand_like",
               "randn_like", "randint_like"]
TORCH_INPLACE = ["uniform_", "normal_", "random_", "bernoulli_", "exponential_", "geometric_", "cauchy_", "log_normal_"]


class RngHub:
    def __init__(self):
        self.mode = "off"  # off | record | inject
        self.guard = False
        self.sites = {}  # (fn, method, line) -> info
        self.data = {}  # (fn, method, line) -> {c: [arrays]}
        self.inject = None  # StFile
        self.inject_names = {}  # (fn, method, line) -> site name
        self.cursor = {}
        self.context = None  # isolated replay: {fn: c}
        self.ctx_base = {}  # isolated replay: call counts of the other functions when the call started
        self.ctx_frames = {}
        self.exhausted = set()
        self.seed_override = None
        self.n_rng = 0
        self.seeds_seen = []

    def caller(self):
        f = sys._getframe(2)
        while f is not None and not (TRACER.is_user(f.f_code) or TRACER.is_loop_code(f.f_code)):
            f = f.f_back
        if f is None:
            return None
        fn = qualname(f.f_code)
        if self.context is not None:
            c = self.context.get(fn)
            if c is None:  # a function called inside the replayed call: base + its n-th frame seen here
                fr = self.ctx_frames.setdefault(fn, [])
                if not any(x is f for x in fr):
                    fr.append(f)
                c = self.ctx_base.get(fn, 0) + next(i for i, x in enumerate(fr) if x is f)
        elif TRACER.is_loop_code(f.f_code):
            c = TRACER.driver_done  # inline draws of a loop driver: keyed by the iteration
        else:
            c = TRACER.active_call(f.f_code)
        return fn, f.f_lineno, c, f.f_code

    def call(self, method, base, args, kwargs, inplace=None):
        if self.mode == "off" or self.guard:
            return base(*args, **kwargs)
        self.guard = True
        try:
            who = self.caller()
            res = base(*args, **kwargs)
            if who is None:
                return res
            fn, line, c, code = who
            val = args[0] if method == "shuffle" and args else res
            if inplace is not None:
                val = inplace
            if is_tensor(val):
                if _tdt(val) is None:
                    return res
                arr = to_np(val)
            else:
                arr = np.asarray(val)
            if arr.dtype.name not in _ST:
                return res
            key = (fn, method, line)
            if self.mode == "record":
                s = self.sites.get(key)
                if s is None:
                    names = RNG_PARAMS.get(method, ())
                    a = {}
                    for i, v in enumerate(args):
                        if i < len(names) and names[i] not in ("size", "x", "a", "length") and isinstance(v, (int, float, bool, np.generic)):
                            a[names[i]] = v.item() if isinstance(v, np.generic) else v
                    for k, v in kwargs.items():
                        if k not in ("size", "out") and isinstance(v, (int, float, bool, np.generic)):
                            a[k] = v.item() if isinstance(v, np.generic) else v
                    s = self.sites[key] = {"fn": fn, "method": method, "line": line, "file": code.co_filename, "calls": 0,
                                           "draws": 0, "dtype": SPEC_DT[arr.dtype.name], "args": a}
                s["calls"] += 1
                s["draws"] += int(arr.size)
                self.data.setdefault(key, {}).setdefault(c, []).append(arr.ravel().copy())
            elif self.mode == "inject":
                name = self.inject_names.get(key)
                t = f"{name}@{c}"
                if name is None or self.inject is None or t not in self.inject:
                    self.exhausted.add(name or f"{fn}.{method}:{line}")
                    return res
                cache = self.cursor.get(t)
                if cache is None:
                    cache = self.cursor[t] = [self.inject.get(t).ravel(), 0]
                flat, pos = cache
                n = int(arr.size)
                if pos + n > flat.size:
                    self.exhausted.add(name)
                    return res
                cache[1] = pos + n
                rec = flat[pos:pos + n].astype(arr.dtype)
                if is_tensor(val):
                    tt = _torch()
                    new = tt.as_tensor(rec.reshape(tuple(val.shape))).to(device=val.device, dtype=val.dtype)
                    if inplace is not None:
                        with tt.no_grad():
                            val.copy_(new)
                        return res
                    if val.requires_grad and new.is_floating_point():
                        new.requires_grad_(True)
                    return new
                if method == "shuffle":
                    if isinstance(val, np.ndarray):
                        val[...] = rec.reshape(val.shape)
                    elif isinstance(val, list):
                        val[:] = rec.tolist()
                    return res
                if np.ndim(res) == 0:
                    return type(res)(rec[0]) if isinstance(res, (float, int, bool)) else rec.reshape(())[()]
                return rec.reshape(np.shape(res))
            return res
        finally:
            self.guard = False

    def site_names(self):
        """(fn, method, line) -> `<fn>.<method>` (+ `#2`.. in source-line order)."""
        groups = {}
        for (fn, m, line) in self.sites:
            groups.setdefault((fn, m), []).append(line)
        out = {}
        for (fn, m), lines in groups.items():
            for i, line in enumerate(sorted(lines)):
                out[(fn, m, line)] = f"{fn}.{m}" + ("" if i == 0 else f"#{i + 1}")
        return out

    def load_inject(self, path):
        self.inject = StFile(path)
        for s in json.loads(self.inject.meta.get("sites", "[]")):
            self.inject_names[(s["fn"], s["method"], s["line"])] = s["name"]
        self.mode = "inject"

    def seed(self, seed, offset=0):
        """a seed the reference sets: remembered (first one names the truth file); --seed-override replaces it"""
        sv = _seed_value(seed)
        if self.seed_override is not None and sv is not None:
            seed = sv = self.seed_override + offset
        if sv is not None:
            self.seeds_seen.append(sv)
        return seed


HUB = RngHub()


def _mk_gen(m, base):
    def f(self, *a, **k):
        return HUB.call(m, lambda *a, **k: base(self, *a, **k), a, k)
    f.__name__ = m
    return f


class TfaGenerator(np.random.Generator):
    """np.random.Generator whose draws go through the hub (record / inject)."""


for _m in RNG_PARAMS:
    _b = getattr(np.random.Generator, _m, None)
    if _b is not None and callable(_b):
        setattr(TfaGenerator, _m, _mk_gen(_m, _b))

_orig_default_rng = np.random.default_rng
_orig_Generator = np.random.Generator
_orig_RandomState = np.random.RandomState
_orig_seed = np.random.seed
_orig_Random = random.Random


class TfaRandomState(np.random.RandomState):
    """numpy legacy RandomState whose draws go through the hub."""

    def __init__(self, seed=None):
        HUB.n_rng += 1
        super().__init__(HUB.seed(seed, HUB.n_rng))

    def seed(self, seed=None):
        return super().seed(HUB.seed(seed))


for _m in LEGACY:
    _b = getattr(np.random.RandomState, _m, None)
    if _b is not None and callable(_b):
        setattr(TfaRandomState, _m, _mk_gen(_m, _b))


class TfaRandom(random.Random):
    """Python random.Random whose draws go through the hub. choice/shuffle/sample/choices draw on indices
    (same generator consumption as on the sequence itself) and record the indices."""

    def seed(self, a=None, version=2):
        return super().seed(HUB.seed(a) if isinstance(a, int) else a, version)

    def choice(self, seq):
        n = len(seq)
        i = HUB.call("choice", lambda: _orig_Random.choice(self, range(n)), (), {})
        return seq[int(i)]

    def shuffle(self, x):
        n = len(x)

        def base():
            p = list(range(n))
            _orig_Random.shuffle(self, p)
            return np.array(p, np.int64)
        perm = HUB.call("shuffle", base, (), {})
        old = list(x)
        for i, j in enumerate(np.asarray(perm).tolist()):
            x[i] = old[j]

    def sample(self, population, k, *, counts=None):
        if counts is not None:
            return _orig_Random.sample(self, population, k, counts=counts)
        pop = list(population) if not isinstance(population, (list, tuple, range, str)) else population
        n = len(pop)
        idx = HUB.call("sample", lambda: np.array(_orig_Random.sample(self, range(n), k), np.int64), (), {})
        return [pop[int(i)] for i in np.asarray(idx).tolist()]

    def choices(self, population, weights=None, *, cum_weights=None, k=1):
        n = len(population)
        idx = HUB.call("choices", lambda: np.array(_orig_Random.choices(self, range(n), weights, cum_weights=cum_weights, k=k), np.int64), (), {})
        return [population[int(i)] for i in np.asarray(idx).tolist()]


for _m in PY_RANDOM:
    _b = getattr(_orig_Random, _m, None)
    if _b is not None:
        setattr(TfaRandom, _m, _mk_gen(_m, _b))


def _seed_value(seed):
    if seed is None or isinstance(seed, bool):
        return None
    if isinstance(seed, (int, np.integer)):
        return int(seed)
    return None


def default_rng(seed=None):
    if isinstance(seed, _orig_Generator):
        return seed
    sv = _seed_value(seed)
    if HUB.seed_override is not None and sv is not None:
        seed = HUB.seed_override + HUB.n_rng
        sv = seed
    HUB.n_rng += 1
    if sv is not None:
        HUB.seeds_seen.append(sv)
    return TfaGenerator(_orig_default_rng(seed).bit_generator)


def _legacy_seed(seed=None):
    sv = _seed_value(seed)
    if HUB.seed_override is not None and sv is not None:
        seed = HUB.seed_override
        sv = seed
    if sv is not None:
        HUB.seeds_seen.append(sv)
    return _orig_seed(seed)


def _patch_torch(torch):
    """torch draws go through the hub: module functions, in-place Tensor methods (nn.init), manual_seed."""
    if getattr(torch, "_tfa_patched", False):
        return
    torch._tfa_patched = True
    for m in TORCH_FUNCS:
        base = getattr(torch, m, None)
        if base is None:
            continue

        def mk(m, base):
            def f(*a, **k):
                return HUB.call(m, base, a, k)
            f.__name__ = m
            f.__doc__ = getattr(base, "__doc__", None)
            return f
        setattr(torch, m, mk(m, base))
    for m in TORCH_INPLACE:
        base = getattr(torch.Tensor, m, None)
        if base is None:
            continue

        def mk_i(m, base):
            def f(self, *a, **k):
                return HUB.call(m, lambda *a, **k: base(self, *a, **k), a, k, inplace=self)
            f.__name__ = m
            return f
        setattr(torch.Tensor, m, mk_i(m, base))
    ms = torch.manual_seed

    def manual_seed(seed):
        return ms(HUB.seed(int(seed)) if _seed_value(seed) is not None else seed)
    torch.manual_seed = manual_seed
    try:
        torch.random.manual_seed = manual_seed
    except AttributeError:
        pass


class _TorchImportHook:
    """Patches torch right after `import torch` (the reference imports it after the hooks are installed)."""
    busy = False

    def find_spec(self, name, path=None, target=None):
        if name != "torch" or self.busy:
            return None
        self.busy = True
        try:
            spec = importlib.util.find_spec("torch")
        finally:
            self.busy = False
        if spec is None or spec.loader is None:
            return spec
        orig = spec.loader.exec_module

        def exec_module(module, orig=orig):
            orig(module)
            _patch_torch(module)
        spec.loader.exec_module = exec_module
        return spec


_HOOKED = False


def install_rng_hooks():
    global _HOOKED
    if _HOOKED:
        return
    _HOOKED = True
    np.random.default_rng = default_rng
    np.random.Generator = TfaGenerator
    np.random.RandomState = TfaRandomState
    np.random.seed = _legacy_seed
    for m in LEGACY:
        base = getattr(np.random.mtrand, m, None) or getattr(np.random, m, None)
        if base is None:
            continue

        def mk(m, base):
            def f(*a, **k):
                return HUB.call(m, base, a, k)
            f.__name__ = m
            return f
        setattr(np.random, m, mk(m, base))
    # Python random: the module functions are bound methods of random._inst
    inst = TfaRandom()
    inst.setstate(random._inst.getstate())
    random._inst = inst
    for m in PY_RANDOM + ["choice", "shuffle", "sample", "choices", "seed", "getstate", "setstate"]:
        if hasattr(random, m) and hasattr(inst, m):
            setattr(random, m, getattr(inst, m))
    random.Random = TfaRandom
    if "torch" in sys.modules:
        _patch_torch(sys.modules["torch"])
    else:
        sys.meta_path.insert(0, _TorchImportHook())


# ------------------------------------------------------------------------------------------ values and trees
CO_SKIP = 0x20 | 0x80 | 0x100 | 0x200  # generator, coroutine, iterable coroutine, async generator
MAX_DEPTH = 4


def qualname(code):
    q = getattr(code, "co_qualname", code.co_name)
    return q.replace(".<locals>", "")


def is_scalar(v):
    return isinstance(v, (bool, int, float, np.bool_, np.integer, np.floating)) and not isinstance(v, np.ndarray)


def scalar_dtype(v):
    if isinstance(v, (bool, np.bool_)):
        return "bool"
    if isinstance(v, (int, np.integer)):
        return "int64"
    return "float64"


def is_rng(v):
    if isinstance(v, (_orig_Generator, _orig_RandomState, random.Random)):
        return True
    t = _torch()
    return t is not None and isinstance(v, t.Generator)


def _is_module(v):
    t = _torch()
    return t is not None and isinstance(v, t.nn.Module)


def _is_optim(v):
    t = _torch()
    return t is not None and isinstance(v, t.optim.Optimizer)


def _opt_params(o):
    return [p for g in o.param_groups for p in g["params"]]


def _user_obj(v):
    """an instance of a class defined in the user's code"""
    if isinstance(v, (type, types.ModuleType, types.FunctionType, types.MethodType, types.BuiltinFunctionType)):
        return False
    if not hasattr(v, "__dict__"):
        return False
    mod = sys.modules.get(type(v).__module__)
    f = getattr(mod, "__file__", None)
    return bool(f) and TRACER.is_user_file(f)


def _structured(v):
    return isinstance(v, dict) or _is_module(v) or _is_optim(v) or _user_obj(v) or \
        (isinstance(v, (list, tuple)) and 0 < len(v) <= 256 and any(storable(x) or _is_module(x) or _user_obj(x) for x in v))


def walk(name, v, depth=0, seen=None, force_obj=False):
    """-> [(name, value)] leaves: arrays/tensors, scalars, rng objects, other values. Recurses into string-keyed
    dicts, lists/tuples holding arrays, torch modules (parameters and buffers), torch optimizers (state and
    param_groups scalars) and objects of user classes. Arrays reachable twice inside one value appear once."""
    if storable(v):
        if seen is not None and depth > 0:
            if id(v) in seen:
                return []
            seen.add(id(v))
        return [(name, v)]
    if is_scalar(v) or is_rng(v) or v is None or isinstance(v, (str, bytes)) or depth >= MAX_DEPTH:
        return [(name, v)]
    if seen is None:
        seen = set()
    out = []
    if isinstance(v, dict):
        if not v or not all(isinstance(k, str) for k in v):
            return [(name, v)]
        for k, x in v.items():
            out += walk(f"{name}.{k}", x, depth + 1, seen)
        return out
    if _is_module(v):
        if id(v) in seen:
            return []
        if "_parameters" not in vars(v):  # nn.Module whose __init__ has not run yet (Module.__init__ itself)
            return [(name, v)]
        seen.add(id(v))
        for pn, p in v.named_parameters():
            if id(p) not in seen:
                seen.add(id(p))
                out.append((f"{name}.{pn}", p))
        for bn, b in v.named_buffers():
            if b is not None and storable(b) and id(b) not in seen:
                seen.add(id(b))
                out.append((f"{name}.{bn}", b))
        for k, x in vars(v).items():
            if k.startswith("_") or k == "training" or callable(x) and not _user_obj(x):
                continue
            out += walk(f"{name}.{k}", x, depth + 1, seen)
        return out
    if _is_optim(v):
        if id(v) in seen:
            return []
        seen.add(id(v))
        ps = _opt_params(v)
        for i, p in enumerate(ps):
            for key, x in (v.state.get(p) or {}).items():
                if storable(x) or is_scalar(x):
                    out.append((f"{name}.state.{i}.{key}", x))
        for gi, g in enumerate(v.param_groups):
            for key, x in g.items():
                if key != "params" and is_scalar(x) and not isinstance(x, bool):
                    out.append((f"{name}.param_groups.{gi}.{key}", x))
        for i, p in enumerate(ps):
            if id(p) not in seen:
                seen.add(id(p))
                out.append((f"{name}.param.{i}", p))
        return out
    if isinstance(v, (list, tuple)):
        if not (0 < len(v) <= 256 and any(storable(x) or _structured(x) for x in v)):
            return [(name, v)]
        for i, x in enumerate(v):
            out += walk(f"{name}.{i}", x, depth + 1, seen)
        return out
    if force_obj and hasattr(v, "__dict__") and not isinstance(v, type) or _user_obj(v):
        if id(v) in seen:
            return []
        seen.add(id(v))
        for k, x in vars(v).items():
            if k.startswith("__") or (callable(x) and not (_is_module(x) or _user_obj(x) or storable(x))):
                continue
            out += walk(f"{name}.{k}", x, depth + 1, seen)
        return out
    return [(name, v)]


def flatten(name, v, depth=0):
    """leaves of a return value or argument (kept for tfa_replay.py)"""
    return walk(name, v, depth)


def _plain_dict(v, depth=0):
    """a dict of arrays/scalars/plain values (nested dicts allowed): rebuilt from its leaves in a replay"""
    if not isinstance(v, dict) or not v or not all(isinstance(k, str) for k in v) or depth >= MAX_DEPTH:
        return False
    for x in v.values():
        if isinstance(x, dict):
            if not _plain_dict(x, depth + 1):
                return False
        elif _structured(x) or is_rng(x):
            return False
    return True


class SkelPickler(pickle.Pickler):
    """Pickles the structure of tree arguments; arrays/tensors become references to recorded leaves, rng objects
    become fresh hooked generators (draws are injected in replays)."""

    def __init__(self, f, ids):
        super().__init__(f, protocol=4)
        self.ids = ids

    def persistent_id(self, obj):
        p = self.ids.get(id(obj))
        if p is not None:
            return p
        if is_rng(obj):
            t = _torch()
            if t is not None and isinstance(obj, t.Generator):
                return ("rng", "torch")
            if isinstance(obj, random.Random):
                return ("rng", "python")
            if isinstance(obj, _orig_RandomState):
                return ("rng", "legacy")
            return ("rng", "numpy")
        return None


def make_skeleton(objs, leaves):
    """objs: tuple of argument values; leaves: [(path, value)] of their arrays -> bytes or None"""
    ids = {}
    for path, v in leaves:
        if storable(v) and id(v) not in ids:
            ids[id(v)] = ("leaf", path, tensor_meta(v) if is_tensor(v) else None)
    buf = io.BytesIO()
    try:
        SkelPickler(buf, ids).dump(tuple(objs))
    except Exception:  # noqa: BLE001 - objects that cannot be pickled: the function is not replayable
        return None
    b = buf.getvalue()
    return b if len(b) <= (64 << 20) else None


class SkelUnpickler(pickle.Unpickler):
    def __init__(self, f, leaves, main_module=None):
        super().__init__(f)
        self.leaves = leaves
        self.main = main_module
        self.cache = {}

    def find_class(self, module, name):
        if module == "__main__" and self.main is not None:
            obj = self.main
            for p in name.split("."):
                obj = getattr(obj, p)
            return obj
        return super().find_class(module, name)

    def persistent_load(self, pid):
        if pid in self.cache:
            return self.cache[pid]
        kind = pid[0]
        if kind == "rng":
            v = {"torch": lambda: _torch().Generator(), "python": lambda: TfaRandom(0), "legacy": lambda: TfaRandomState(0)}.get(
                pid[1], lambda: TfaGenerator(np.random.PCG64(0)))()
        else:
            _, path, meta = pid
            a = self.leaves.get(path)
            if a is None:
                raise KeyError(f"leaf {path} not recorded")
            v = from_np(np.array(a, copy=True) if isinstance(a, np.ndarray) else a, meta)
        self.cache[pid] = v
        return v


def load_skeleton(b, leaves, main_module=None):
    return SkelUnpickler(io.BytesIO(b), leaves, main_module).load()


def set_path(root, parts, value):
    """set a scalar leaf by its path (attributes, dict keys, list indices, optimizer state/param_groups)"""
    o = root
    for i, p in enumerate(parts[:-1]):
        if _is_optim(o) and p == "state":
            o = o.state.setdefault(_opt_params(o)[int(parts[i + 1])], {})
            rest = parts[i + 2:]
            if not rest:
                return
            return set_path(o, rest, value) if len(rest) > 1 else o.__setitem__(rest[0], value)
        if isinstance(o, dict):
            o = o[p]
        elif isinstance(o, (list, tuple)):
            o = o[int(p)]
        else:
            o = getattr(o, p)
    last = parts[-1]
    if isinstance(o, dict):
        o[last] = value
    elif isinstance(o, list):
        o[int(last)] = value
    elif not isinstance(o, tuple):
        setattr(o, last, value)


# ------------------------------------------------------------------------------------------ loops
_LOOPS = {}


class Loop:
    def __init__(self, start, end, dest, node, score):
        self.start, self.end, self.dest, self.node, self.score = start, end, dest, node, score


def _called_names(node):
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            out.add(f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None)
    out.discard(None)
    return out


def _source_tree(code):
    """(ast of the code's own source, line offset) or None"""
    if code.co_name == "<module>":
        src = open(code.co_filename, encoding="utf-8").read()
        return ast.parse(src), 0
    lines, first = inspect.getsourcelines(code)
    tree = ast.parse(textwrap.dedent("".join(lines)))
    root = tree.body[0] if tree.body else tree
    return root, first - 1


def code_loops(code):
    """Top-level loops (not nested in another loop or a nested def) of a function or module code object,
    with their backward-jump destination offset (one iteration ends at each jump there)."""
    r = _LOOPS.get(code)
    if r is not None:
        return r
    r = []
    try:
        root, off = _source_tree(code)
    except Exception:  # noqa: BLE001
        _LOOPS[code] = r
        return r
    nodes = []

    def visit(node):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(ch, (ast.For, ast.While, ast.AsyncFor)):
                nodes.append(ch)
            else:
                visit(ch)
    visit(root)
    try:
        ins = list(dis.get_instructions(code))
    except Exception:  # noqa: BLE001
        ins = []
    line_of, last = {}, None
    for x in ins:
        ln = x.positions.lineno if x.positions is not None else None
        last = ln if ln is not None else last
        line_of[x.offset] = last
    for n in nodes:
        s, e = n.lineno + off, n.end_lineno + off
        targets = []
        for x in ins:
            if x.opname.startswith("JUMP_BACKWARD") and line_of.get(x.offset) is not None and s <= line_of[x.offset] <= e:
                tgt = getattr(x, "jump_target", None)
                tgt = x.argval if tgt is None else tgt
                if isinstance(tgt, int) and line_of.get(tgt) is not None and s <= line_of[tgt] <= e:
                    targets.append(tgt)
        if targets:
            r.append(Loop(s, e, min(targets), n, len(_called_names(n))))
    _LOOPS[code] = r
    return r


def training_loop(code):
    """the top-level loop of `code` that calls the most distinct functions (the training loop) or None"""
    ls = code_loops(code)
    if not ls:
        return None
    best = max(ls, key=lambda x: (x.score, x.end - x.start))
    return best if best.score > 0 else None


def loop_at(code, line):
    return next((x for x in code_loops(code) if x.start == line), None)


# ------------------------------------------------------------------------------------------ tracer
class FnInfo:
    def __init__(self, code, root):
        self.code = code
        self.name = qualname(code)
        try:
            rel = os.path.relpath(code.co_filename, root)
        except ValueError:
            rel = code.co_filename
        self.where = f"{rel.replace(os.sep, '/')}:{code.co_firstlineno}"
        self.calls = 0
        self.is_arr = False
        self.has_children = False
        self.parents = {}
        self.rec = set()
        self.rec_stopped = False
        self.bytes = 0
        self.in_spec = {}  # name -> (dtype name, shape)
        self.out_spec = {}
        self.in_order = []
        self.out_order = []
        self.scalars = {}  # tensor name (in/x or out/0) -> {c: value}
        self.template = None  # [(argname, kind, payload)]
        self.skeleton = None  # pickled tree arguments (first recorded call)
        self.tmeta = {}  # leaf name -> tensor meta (torch leaves)
        self.module = None
        self.file = code.co_filename
        self.ret_kind = None
        self.site = None  # (caller code, line) of the first call
        self.is_loop = False
        self.keep_names = False


class Entry:
    __slots__ = ("fn", "c", "rec", "arr", "inputs", "depth", "step", "dicts", "lvl", "loop", "kids")

    def __init__(self, fn, c, rec, arr, depth, step):
        self.fn, self.c, self.rec, self.arr, self.depth, self.step = fn, c, rec, arr, depth, step
        self.inputs = None
        self.dicts = ()
        self.lvl = 0
        self.loop = False
        self.kids = False


class Tracer:
    """Call tracer. Finds the training step (driver), records the boundary tensors of the step functions,
    counts primary steps. The recording window ends `k` primary steps after the last primary step in which a
    function ran for the first time (e.g. SAC's updates after learning_starts), so it always covers real
    learning steps; `max_steps` caps it. See the module docstring for function and loop drivers."""

    def __init__(self):
        self.roots = []
        self.user_cache = {}
        self.file_cache = {}
        self.fns = {}
        self.stack = []
        self.driver = None  # primary
        self.drivers = []
        self.driver_name = None
        self.driver_depth = None
        self.driver_parent = None
        self.driver_done = 0
        self.last_new = 0
        self.expect = set()
        self.bases = {}
        self.phase = "off"  # record | measure | off
        self.k = 64
        self.max_steps = 100000
        self.stop_at = None
        self.budget = 48 << 20
        self.spill = None
        self.steps_file = None
        self.on_k = None
        self.perturb_ulp = 0
        self.perturbed = False
        self.pre = {}  # fn -> calls made before the primary driver's first call (init)
        self.tool = None
        self.root = os.getcwd()
        self.loop = None  # loop driver: Loop + code/frame/module
        self.loop_code = None
        self.jumps = {}  # (code, dest) -> backward jumps seen before a driver was found
        self.calllog = []  # before a driver: (FnInfo, host chain) per call
        self.loop_names = {}  # loop-local name -> (dtype, shape)
        self.loop_bytes = 0
        self.loop_rec = 0  # iterations whose locals were recorded
        self.loop_lists = set()  # loop locals that are Python lists of numbers

    # -- user code
    def is_user_file(self, fn):
        r = self.file_cache.get(fn)
        if r is None:
            p = os.path.abspath(fn) if fn and not fn.startswith("<") else ""
            low = p.lower()
            r = bool(p) and any(low.startswith(x) for x in self.roots) and "site-packages" not in low \
                and "dist-packages" not in low and not low.startswith(HERE.lower())
            self.file_cache[fn] = r
        return r

    def is_user(self, code):
        r = self.user_cache.get(code)
        if r is None:
            r = self.is_user_file(code.co_filename) and not (code.co_flags & CO_SKIP) and not code.co_name.startswith("<")
            self.user_cache[code] = r
        return r

    def is_host(self, code):
        """user functions and the user's module-level code (a training loop may sit at module level)"""
        return self.is_user(code) or (code.co_name == "<module>" and self.is_user_file(code.co_filename))

    def is_loop_code(self, code):
        return code is self.loop_code and code is not None

    def active_call(self, code):
        for e in reversed(self.stack):
            if e.fn.code is code:
                return e.c
        return 0

    def fn(self, code):
        f = self.fns.get(code)
        if f is None:
            f = self.fns[code] = FnInfo(code, self.root)
        return f

    def host_chain(self, frame):
        """user/module frames below `frame`, outermost first"""
        chain = []
        f = frame.f_back if frame is not None else None
        while f is not None:
            if self.is_host(f.f_code):
                chain.append(f)
            f = f.f_back
        chain.reverse()
        return chain

    def set_primary(self, fi, c, depth, pname, frame=None):
        self.driver = fi
        self.driver_name = fi.name
        self.drivers.append(fi)
        self.driver_depth = depth
        self.driver_parent = pname
        # call counts at the driver's FIRST call (it may be recognised only after c completed calls)
        snap = getattr(fi, "snap", None)
        self.pre = {f.name: (snap.get(f.name, 0) if snap is not None else f.calls - (1 if f is fi else 0)) for f in self.fns.values()}
        self.pre[fi.name] = 0
        self.driver_done = 0
        for _ in range(c):  # completed calls before it was recognised
            self.driver_done += 1
            self.step_line()
        self.last_new = 0
        cf = frame.f_back if frame is not None else None  # the Python caller (holds the training loop)
        g = cf.f_globals if cf is not None else {}
        user = {n for n in _loop_callees(cf.f_code if cf is not None else None, fi.code.co_name)
                if getattr(g.get(n), "__code__", None) is not None and self.is_user(g[n].__code__)}
        self.expect = user - {f.code.co_name for f in self.fns.values() if f.calls}
        self.calllog = []
        self._jump_events(False)

    def loop_name(self, code, L):
        return f"{qualname(code)}#L{L.start}"

    def set_loop_driver(self, hf, L, completed=None):
        """one iteration of loop L in frame hf is the training step"""
        code = hf.f_code
        fi = FnInfo(code, self.root)
        fi.name = self.loop_name(code, L)
        try:
            rel = os.path.relpath(code.co_filename, self.root)
        except ValueError:
            rel = code.co_filename
        fi.where = f"{rel.replace(os.sep, '/')}:{L.start}"
        fi.is_loop = True
        fi.keep_names = True
        fi.is_arr = True
        self.loop = L
        L.code, L.frame, L.module = code, hf, code.co_name == "<module>"
        self.loop_code = code
        for e in reversed(self.stack):
            if e.fn.code is code:
                e.loop = True
                break
        # calls before the loop started = calls in the log before the first call made from inside the loop
        i0 = next((i for i, (_, ch) in enumerate(self.calllog) if any(cd is code and L.start <= ln <= L.end for cd, ln in ch)),
                  len(self.calllog))
        cnt = {}
        for f, _ in self.calllog[:i0]:
            cnt[f.name] = cnt.get(f.name, 0) + 1
        self.calllog = []
        self.driver = fi
        self.driver_name = fi.name
        self.drivers.append(fi)
        self.driver_depth = 0
        self.driver_parent = None
        self.pre = {f.name: cnt.get(f.name, 0) for f in self.fns.values()}
        self.pre[fi.name] = 0
        self.driver_done = 0
        for _ in range(self.jumps.get((code, L.dest), 0) if completed is None else completed):
            self.driver_done += 1
            self.step_line()
        self.last_new = 0
        g = hf.f_globals
        user = {n for n in _called_names(L.node) if getattr(g.get(n), "__code__", None) is not None and self.is_user(g[n].__code__)}
        self.expect = user - {f.code.co_name for f in self.fns.values() if f.calls}
        # persistent state = the array locals of the loop's frame
        try:
            loc = dict(hf.f_locals)
        except Exception:  # noqa: BLE001
            loc = {}
        st = set()
        for n, v in loc.items():
            if n.startswith("_") or isinstance(v, (types.ModuleType, types.FunctionType, type)):
                continue
            for m, x in walk(n, v, 0, set()):
                if storable(x):
                    fi.in_spec[m] = (dtype_name(x), list(x.shape))
                    fi.in_order.append(m)
                    st.add(m)
        fi.state_leaves = st
        self._jump_events(True)

    def find_host(self, frame):
        """(host frame, its training loop, code of the function the host's loop called on the way to `frame`)"""
        chain = self.host_chain(frame)
        for i, hf in enumerate(chain):
            L = training_loop(hf.f_code)
            if L is not None and L.start <= hf.f_lineno <= L.end:
                d = chain[i + 1].f_code if i + 1 < len(chain) else frame.f_code
                return hf, L, d
        return None

    def decide(self, fi, c, depth, pname, frame):
        """an array function runs again and no driver is known yet: pick the training step"""
        h = self.find_host(frame)
        if h is None:
            if c == 1 and fi.has_children and not any(e.arr and e.fn.calls == 1 for e in self.stack):
                self.set_primary(fi, c, depth, pname, frame)
            return
        hf, L, dcode = h
        if self.driver_name is not None and self.driver_name != self.loop_name(hf.f_code, L):
            return
        d = fi if dcode is fi.code else self.fns.get(dcode)
        composite = d is not None and d.is_arr and (d is not fi or fi.has_children)
        leaf_sib = any(g is not d and g.is_arr and g.calls and not g.has_children and g.site is not None
                       and g.site[0] is hf.f_code and L.start <= g.site[1] <= L.end for g in self.fns.values())
        if composite and not leaf_sib and self.driver_name is None:
            if d is fi:
                self.set_primary(fi, c, depth, pname, frame)
            return  # wait until the composite function repeats
        self.set_loop_driver(hf, L)

    # -- events
    def on_start(self, code, frame):
        fi = self.fn(code)
        c = fi.calls
        fi.calls += 1
        if self.phase != "record":
            self.stack.append(Entry(fi, c, False, False, 0, False))
            return
        if c == 0:
            self.last_new = self.driver_done
            fi.first_step = self.driver_done
            if self.driver is None:
                fi.snap = {f.name: f.calls - (1 if f is fi else 0) for f in self.fns.values()}
            self.expect.discard(code.co_name)
            cf = frame.f_back
            while cf is not None and not self.is_host(cf.f_code):
                cf = cf.f_back
            fi.site = (cf.f_code, cf.f_lineno) if cf is not None else None
        if fi.module is None:
            fi.module = frame.f_globals.get("__name__")
        if self.driver is None and len(self.calllog) < 500000:
            self.calllog.append((fi, tuple((f.f_code, f.f_lineno) for f in self.host_chain(frame))))
        nargs = code.co_argcount + code.co_kwonlyargcount + bool(code.co_flags & 0x04) + bool(code.co_flags & 0x08)
        loc = frame.f_locals
        args = [(n, loc[n]) for n in code.co_varnames[:nargs] if n in loc]
        leaves = []
        argleaves = {}
        for n, v in args:
            sub = walk(n, v, 0, None, force_obj=(n == "self"))
            argleaves[n] = sub
            leaves += sub
            if c == 0 and any(storable(x) for _, x in sub):
                fi.state_leaves = getattr(fi, "state_leaves", set()) | {m for m, x in sub if storable(x) or is_scalar(x)}
        has_arr = any(storable(v) for _, v in leaves)
        fi.is_arr = fi.is_arr or has_arr
        parent = None
        for e in reversed(self.stack):
            if e.arr:
                parent = e
                break
        depth = parent.depth + 1 if parent else 1
        pname = parent.fn.name if parent else "<root>"
        if parent is not None and has_arr:
            parent.fn.has_children = True
        if self.driver is None and has_arr:
            if self.driver_name is not None and "#L" not in self.driver_name:
                if self.driver_name == fi.name:
                    self.set_primary(fi, c, depth, pname, frame)
            elif c >= 1:
                self.decide(fi, c, depth, pname, frame)
        lvl = 0
        top = self.stack[-1] if self.stack else None
        if self.loop is not None:
            if (top is None and self.loop.module) or (top is not None and top.loop):
                lvl = 1
                pname = self.driver.name
            elif top is not None and top.lvl == 1:
                lvl = 2
                pname = top.fn.name
                if has_arr:
                    top.kids = True
        fi.parents[pname] = fi.parents.get(pname, 0) + 1
        if self.perturb_ulp and not self.perturbed and (fi is self.driver or (self.loop is not None and lvl == 1)):
            # perturb the initial state (driver's float arrays) by N ulp of the native precision (f32)
            # (loop driver: the float arrays of the first step-function call of the loop body)
            for _, v in leaves:
                if isinstance(v, np.ndarray) and v.dtype.kind == "f" and v.flags.writeable and v.size:
                    for _i in range(self.perturb_ulp):
                        v[...] = np.nextafter(v.astype(np.float32), np.float32(np.inf)).astype(v.dtype)
                elif is_tensor(v) and v.is_floating_point() and v.numel():
                    t = _torch()
                    with t.no_grad():
                        for _i in range(self.perturb_ulp):
                            v.copy_(t.nextafter(v.float(), t.tensor(float("inf"), device=v.device)).to(v.dtype))
            self.perturbed = True
        is_driver = fi in self.drivers
        rec = False
        is_step = False
        if self.loop is not None:
            is_step = lvl in (1, 2) and has_arr and not is_driver
            rec = is_step or (is_driver and c == 0)
        elif has_arr and not is_driver:
            if self.driver is None:
                rec = depth <= 3
            else:
                # children of any function on the driver level (a sibling may become a driver at its return)
                is_step = parent is not None and parent.depth == self.driver_depth and not any(e.step for e in self.stack)
                rec = is_step
        elif is_driver and c == 0 or (self.driver is None and has_arr and c == 0):
            rec = True  # its arguments describe the persistent state
        if rec and fi.rec_stopped:
            rec = False
        e = Entry(fi, c, rec, has_arr, depth, is_step)
        e.lvl = lvl
        if rec:
            self._record_inputs(fi, c, e, args, argleaves)
        self.stack.append(e)

    def _record_inputs(self, fi, c, e, args, argleaves):
        # call counts of every function when this call starts: an isolated replay of the call gives the
        # functions it calls their original call index (RNG draws are keyed by it)
        self.bases.setdefault(fi.name, {})[c] = {f.name: f.calls for f in self.fns.values() if f is not fi}
        e.inputs = []
        e.dicts = []
        tmpl = []
        trees, tree_leaves = [], []
        for n, v in args:
            sub = argleaves[n]
            if is_rng(v):
                tmpl.append((n, "rng", None))
            elif storable(v) or is_scalar(v):
                tmpl.append((n, "leaf", None))
            elif isinstance(v, dict) and _plain_dict(v):
                tmpl.append((n, "dict", None))
                e.dicts.append((n, v, dict(sub), False))
            elif (n == "self" and hasattr(v, "__dict__") and not isinstance(v, type)) or _structured(v):
                tmpl.append((n, "tree", len(trees)))
                trees.append(v)
                tree_leaves += sub
                e.dicts.append((n, v, dict(sub), True))
            else:
                tmpl.append((n, "const", _picklable(v)))
        if fi.template is None:
            fi.template = tmpl
            if trees:
                fi.skeleton = make_skeleton(trees, tree_leaves)
        kinds = {n: k for n, k, _ in tmpl}
        for n, v in [x for n_, _ in args for x in argleaves[n_]]:
            t = f"in/{n}"
            if storable(v):
                fi.bytes += self.spill.add(f"{fi.name}/{t}@{c}", v)
                if n not in fi.in_spec:
                    fi.in_spec[n] = (dtype_name(v), list(v.shape))
                    fi.in_order.append(n)
                    if is_tensor(v):
                        fi.tmeta[n] = tensor_meta(v)
                e.inputs.append((n, v, None))
            elif is_scalar(v):
                fi.scalars.setdefault(t, {})[c] = v.item() if isinstance(v, np.generic) else v
                if n not in fi.in_spec:
                    fi.in_spec[n] = (scalar_dtype(v), [])
                    fi.in_order.append(n)
            elif is_rng(v):
                pass
            elif kinds.get(n.split(".", 1)[0]) == "tree":
                pass  # structure lives in the skeleton
            else:
                fi.scalars.setdefault(f"const/{n}", {})[c] = _picklable(v)
        # keep copies to detect in-place updates of array arguments
        e.inputs = [(n, v, snap(v)) for n, v, _ in e.inputs] if fi.calls <= 2 or getattr(fi, "inplace", False) else \
            [(n, v, None) for n, v, _ in e.inputs]
        if fi.bytes > self.budget:
            fi.rec_stopped = True

    def _out(self, fi, c, n, v):
        t = f"out/{n}"
        if storable(v):
            fi.bytes += self.spill.add(f"{fi.name}/{t}@{c}", v)
            if n not in fi.out_spec:
                fi.out_spec[n] = (dtype_name(v), list(v.shape))
                fi.out_order.append(n)
                if is_tensor(v):
                    fi.tmeta.setdefault(n, tensor_meta(v))
        elif is_scalar(v):
            fi.scalars.setdefault(t, {})[c] = v.item() if isinstance(v, np.generic) else v
            if n not in fi.out_spec:
                fi.out_spec[n] = (scalar_dtype(v), [])
                fi.out_order.append(n)

    def on_return(self, code, rv):
        while self.stack:
            e = self.stack.pop()
            if e.fn.code is code:
                break
            # frames that unwound without an event
        else:
            return
        fi = e.fn
        if e.rec and self.phase == "record":
            outs = []
            if isinstance(rv, (tuple, list)) and not storable(rv):
                for i, v in enumerate(rv):
                    outs += walk(str(i), v)
                fi.ret_kind = fi.ret_kind or ("tuple" if isinstance(rv, tuple) else "list")
            elif rv is not None:
                outs += walk("0", rv)
                fi.ret_kind = fi.ret_kind or "single"
            for n, v in outs:
                self._out(fi, e.c, n, v)
            done = set()
            for n, obj, cp in e.inputs or []:
                if cp is not None and changed(obj, cp):
                    fi.inplace = True
                    self._out(fi, e.c, n, obj)
                    done.add(n)
            # state dicts / objects updated by rebinding (st["q1"] = ..., self.state = ...): the new leaves are outputs
            for an, d, before, tree in getattr(e, "dicts", ()):
                for m, x in walk(an, d, 0, None, force_obj=(an == "self")):
                    if m in done:
                        continue
                    old = before.get(m, None)
                    if m not in before or (x is not old and not (is_scalar(x) and is_scalar(old) and x == old)):
                        if storable(x) or is_scalar(x):
                            self._out(fi, e.c, m, x)
            fi.rec.add(e.c)
        if self.loop is not None:
            if e.lvl == 1 and (e.kids or fi.has_children) and fi not in self.drivers and self.phase == "record":
                self.drivers.append(fi)  # composite function in the loop body: its children are step functions
        elif (self.driver is not None and fi not in self.drivers and e.depth == self.driver_depth and fi.has_children
                and fi.parents.get(self.driver_parent) and self.phase == "record"):
            self.drivers.append(fi)  # sibling training-step function (e.g. SAC train_step next to env_step)
        if fi is self.driver:
            self.driver_step()

    def driver_step(self):
        self.driver_done += 1
        self.step_line()
        if self.phase == "record" and self.on_k:
            if self.stop_at is not None:
                if self.driver_done >= self.stop_at:
                    self.on_k()
            elif (self.driver_done - self.last_new >= self.k and not self.expect) or self.driver_done >= self.max_steps:
                self.on_k()

    def loop_iteration(self):
        """end of one iteration of the loop driver"""
        if self.phase == "record":
            self.record_loop_locals()
        self.driver_step()

    def record_loop_locals(self):
        """array locals of the loop frame (and lists of numbers, e.g. finished-episode returns) at the iteration end"""
        if self.loop_bytes > self.budget or self.loop is None:
            return
        try:
            loc = dict(self.loop.frame.f_locals)
        except Exception:  # noqa: BLE001
            return
        it = self.driver_done
        for n, v in loc.items():
            if n.startswith("_") or isinstance(v, (types.ModuleType, types.FunctionType, type)):
                continue
            if isinstance(v, list) and len(v) <= 100000 and all(isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) for x in v):
                items = [(n, np.asarray(v, np.float64))]
                self.loop_lists.add(n)
            else:
                items = [(m, x) for m, x in walk(n, v, 0, set()) if storable(x)]
            for m, x in items:
                self.loop_bytes += self.spill.add(f"{self.driver.name}/out/{m}@{it}", x)
                if m not in self.loop_names:
                    self.loop_names[m] = (dtype_name(x), list(x.shape))
        self.loop_rec = it + 1

    def on_unwind(self, code):
        while self.stack:
            e = self.stack.pop()
            if e.fn.code is code:
                break

    def on_jump(self, code, dest):
        """backward jump in host code (record phase): loop iterations"""
        if self.loop is not None:
            if code is self.loop_code and dest == self.loop.dest:
                self.loop_iteration()
            return
        k = (code, dest)
        self.jumps[k] = self.jumps.get(k, 0) + 1
        dn = self.driver_name
        if self.driver is None and dn and "#L" in dn:  # explicit --driver <fn>#L<line>
            fnq, line = dn.rsplit("#L", 1)
            if qualname(code) == fnq and line.isdigit():
                L = loop_at(code, int(line))
                if L is not None and dest == L.dest:
                    f = sys._getframe(2)
                    while f is not None and f.f_code is not code:
                        f = f.f_back
                    if f is not None:
                        self.set_loop_driver(f, L, completed=0)
                        self.loop_iteration()

    def step_line(self):
        if self.steps_file:
            tag = "record" if self.phase == "record" else "measure"
            with open(self.steps_file, "a") as f:
                f.write(f"{time.perf_counter():.6f} {tag} step={self.driver_done}\n")

    # -- installation
    def _jump_events(self, loop):
        """JUMP events: everywhere in host code before a driver is known, only in the loop driver's code after"""
        if self.tool is None:
            return
        M = sys.monitoring
        base = M.events.PY_START | M.events.PY_RETURN | M.events.PY_UNWIND
        if self.phase == "record":
            M.set_events(self.tool, base)
        if loop and self.loop_code is not None:
            M.set_local_events(self.tool, self.loop_code, M.events.JUMP)

    def start(self):
        self.phase = "record"
        if hasattr(sys, "monitoring"):
            M = sys.monitoring
            for tid in (5, 4, 3, 2, 1, 0):
                if M.get_tool(tid) is None:
                    self.tool = tid
                    break
            if self.tool is None:
                raise SystemExit("tfa_record: no free sys.monitoring tool id")
            M.use_tool_id(self.tool, "tfa_record")
            DIS = M.DISABLE

            def start(code, off):
                if not self.is_user(code):
                    return DIS
                self.on_start(code, sys._getframe(1))

            def ret(code, off, rv):
                if not self.is_user(code):
                    return DIS
                self.on_return(code, rv)

            def unwind(code, off, exc):
                if self.is_user(code):
                    self.on_unwind(code)

            def jump(code, off, dest):
                if self.loop is not None:
                    if code is not self.loop_code:
                        return DIS
                    if dest != self.loop.dest:
                        return DIS
                    if self.phase == "record":
                        self.on_jump(code, dest)
                    else:
                        self.driver_done += 1
                        self.step_line()
                    return None
                if self.driver is not None or dest >= off or not self.is_host(code):
                    return DIS
                self.on_jump(code, dest)

            M.register_callback(self.tool, M.events.PY_START, start)
            M.register_callback(self.tool, M.events.PY_RETURN, ret)
            M.register_callback(self.tool, M.events.PY_UNWIND, unwind)
            M.register_callback(self.tool, M.events.JUMP, jump)
            ev = M.events.PY_START | M.events.PY_RETURN | M.events.PY_UNWIND
            if self.driver_name is None or "#L" in self.driver_name:
                ev |= M.events.JUMP
            M.set_events(self.tool, ev)
        else:
            def prof(frame, event, arg):
                if event == "call" and self.is_user(frame.f_code):
                    self.on_start(frame.f_code, frame)
                elif event == "return" and self.is_user(frame.f_code):
                    self.on_return(frame.f_code, arg)
            sys.setprofile(prof)

    def to_measure(self):
        """Drop every hook except the step counter of the driver."""
        self.phase = "measure"
        HUB.mode = "off" if HUB.mode == "record" else HUB.mode
        if self.tool is not None:
            M = sys.monitoring
            M.set_events(self.tool, 0)
            M.register_callback(self.tool, M.events.PY_START, None)
            M.register_callback(self.tool, M.events.PY_UNWIND, None)
            if self.loop is not None:
                M.register_callback(self.tool, M.events.PY_RETURN, None)
                M.set_local_events(self.tool, self.loop_code, M.events.JUMP)  # the jump callback counts in measure phase
            elif self.driver is not None:
                M.register_callback(self.tool, M.events.JUMP, None)
                M.set_local_events(self.tool, self.driver.code, M.events.PY_RETURN)
                drv = self.driver.code

                def ret(code, off, rv):
                    if code is drv:
                        self.driver_done += 1
                        self.step_line()
                M.register_callback(self.tool, M.events.PY_RETURN, ret)
            else:
                M.register_callback(self.tool, M.events.PY_RETURN, None)
                M.register_callback(self.tool, M.events.JUMP, None)
        else:
            drv = self.driver.code if self.driver else None

            def prof(frame, event, arg):
                if event == "return" and frame.f_code is drv:
                    self.driver_done += 1
                    self.step_line()
            sys.setprofile(prof if drv else None)


TRACER = Tracer()


def _picklable(v):
    try:
        pickle.dumps(v)
        return v
    except Exception:
        return None


# ------------------------------------------------------------------------------------------ spec
ALIASES = {"batch_size": ("batch_size", "mb_size"), "buffer_size": ("buffer_size", "replay_size", "buffer"),
           "n_env": ("n_env", "n_envs", "num_envs", "envs", "num_env"), "t_len": ("t_len", "num_steps", "n_steps", "rollout_len", "horizon"),
           "hidden": ("hidden", "hidden_size", "hidden_dim", "width"), "n_mb": ("n_mb", "minibatches", "num_minibatches", "n_minibatches"),
           "epochs": ("epochs", "update_epochs", "n_epochs", "ppo_epochs")}
ALGO_KEYS = [("ppo", ("ppo", "clip_coef", "clip_range", "clip_param")), ("sac", ("sac", "alpha", "q1", "soft_q")),
             ("dqn", ("dqn", "epsilon", "target_q", "replay")), ("td3", ("td3", "policy_noise")), ("ddpg", ("ddpg",)),
             ("a2c", ("a2c",)), ("reinforce", ("reinforce",))]


def _canon(k):
    for c, al in ALIASES.items():
        if k in al:
            return c
    return k


def role_for(fn, n, dt, shape, io, ins):
    low = fn.lower() + "/" + n.lower()
    if io == "out":
        if dt == "bool":
            return "done"
        if "obs" in fn.lower() or "observe" in fn.lower():
            return "obs"
        if dt.startswith("int") and any(w in fn.lower() for w in ("action", "sample", "act")):
            return "action"
        for i_n, (i_dt, i_sh) in ins.items():
            if i_sh == shape and i_dt == dt and "state" in i_n.lower().split(".")[-1]:
                return "sim_state"
        return None
    if "param" in low:
        return "params"
    return None


def _loop_callees(code, driver):
    """Names called inside the innermost loop of `code` (the driver's caller) that also calls `driver`:
    functions the training loop will run (e.g. updates gated behind learning_starts), so the recording
    window stays open until each has run once."""
    if code is None:
        return set()
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(code)))
    except (OSError, TypeError, SyntaxError):
        return set()

    best = None
    for n in ast.walk(tree):
        if isinstance(n, (ast.For, ast.While, ast.AsyncFor)) and driver in _called_names(n):
            if best is None or (n.lineno >= best.lineno and n.end_lineno <= best.end_lineno):
                best = n
    return (_called_names(best) - {driver}) if best is not None else set()


def state_role(path, dt, shape, n_env):
    """Role of one persistent tensor from its name path, dtype and shape (no project-specific names)."""
    l = path.lower()
    parts = l.split(".")
    short = next((x for x in reversed(parts) if not x.isdigit()), parts[-1]).rstrip("_") or parts[-1]  # params.3 -> params
    is_f = dt.startswith("float")
    if any(w in l.split(".")[:-1] or short.startswith(w) for w in ("buf", "buffer", "replay", "memory", "storage", "rb")) \
            or (len(shape) >= 2 and isinstance(shape[0], int) and shape[0] >= 1000 and shape[0] != n_env):
        return "replay"
    if re.search(r"(^|_)(m|v|m1|m2|exp_avg|exp_avg_sq)$", short) or "adam" in short or "moment" in short or short in ("opt_step", "opt_state") \
            or ".state." in l and any(w in l for w in ("opt", "adam")):
        return "opt_state"
    if not shape and not is_f:
        if any(w in short for w in ("step", "pos", "size", "count", "iter", "global", "n_")):
            return "counter"
        return "sim_state"
    if re.search(r"(^|\.)(weight|bias)$", l) or (is_f and shape and not any(w in l for w in ("opt", "adam"))
                                                                   and re.search(r"(^|_)(params?|weights?|theta|kernel|w\d*|b\d*|bias\d*)$", short)):
        return "params"
    if is_f and len(shape) == 1 and shape[0] >= 256 and shape[0] != n_env:
        return "params"
    if is_f and not shape and any(w in short for w in ("alpha", "temp", "beta", "log_")):
        return "params"
    if shape and shape[0] == n_env:
        if re.search(r"(^|_)(ret|return|returns|len|length|stats?|score|rew|reward|rewards)(_|$)", short):
            return "stat"
        return "sim_state"
    return "other"


def build_spec(entry, k, seed, step_fns, hp, consts, cr):
    drv = TRACER.driver
    drivers = TRACER.drivers or ([drv] if drv else [])
    hpar = {}
    for k_, v in hp.items():
        if v is None or isinstance(v, (list, dict, tuple)):
            continue
        hpar[_canon(k_)] = v
    # constant scalars and dict-of-scalars passed to step functions are hyperparameters too
    for fi in step_fns:
        for t, vals in fi.scalars.items():
            if not t.startswith("in/"):
                continue
            vs = list(vals.values())
            if vs and all(v == vs[0] for v in vs) and not t.startswith(tuple(f"in/{n}." for n in _state_args(fi))):
                key = _canon(t[3:].split(".")[-1])
                hpar.setdefault(key, vs[0])
    ps = {c: int(hpar[c]) for c in ALIASES if isinstance(hpar.get(c), (int, np.integer)) and not isinstance(hpar.get(c), bool)}
    n_env = ps.get("n_env")
    # dim names: only shape-like names, unique values
    cand = {}

    def add(name, val, prio):
        if isinstance(val, (int, np.integer)) and not isinstance(val, bool) and val > 1:
            cand.setdefault(int(val), []).append((prio, name))
    for n in ("n_env", "t_len", "hidden", "batch_size", "buffer_size"):
        if n in ps:
            add(n, ps[n], 0)
    if "n_env" in ps and "t_len" in ps:
        add("batch", ps["n_env"] * ps["t_len"], 1)
        add("t_len+1", ps["t_len"] + 1, 2)
        if "n_mb" in ps and (ps["n_env"] * ps["t_len"]) % ps["n_mb"] == 0:
            add("mb", ps["n_env"] * ps["t_len"] // ps["n_mb"], 1)
    for n, v in consts.items():
        nm = n.lower()
        for suf in ("_dim", "_size"):
            if nm.endswith(suf):
                nm = nm[: -len(suf)]
        add(nm, v, 3)
    for n, v in hpar.items():
        if n not in ps and (n.startswith(("n_", "num_")) or n.endswith(("_dim", "_size")) or "hidden" in n):
            add(n, v, 4)
    used = {}

    def dim(v):
        opts = cand.get(int(v), [])
        if not opts:
            return int(v)
        best = min(p for p, _ in opts)
        top = [n for p, n in opts if p == best]
        if len(top) != 1:
            return int(v)
        used[top[0]] = int(v)
        return top[0]

    def tspec(n, dt, sh, role=None):
        d = {"name": n, "shape": [dim(x) for x in sh], "dtype": SPEC_DT.get(dt, dt)}
        if role:
            d["role"] = role
        return d

    # per-call output roles first (sim functions identify the env driver)
    roles = {fi.name: {n: role_for(fi.name, n, *fi.out_spec[n], "out", fi.in_spec) for n in fi.out_order} for fi in step_fns}
    by_driver = {}
    for fi in step_fns:
        d = next((x for x in drivers if x.name in fi.parents), drv)
        by_driver.setdefault(d.name if d else "<root>", []).append(fi)
    env_drivers = {dn for dn, fs in by_driver.items() if any(r in ("sim_state", "done") for f in fs for r in roles[f.name].values() if r)}
    dcalls = {d.name: d for d in drivers}

    def per_step(fi, dn):
        d = dcalls.get(dn)
        if d is None:
            return 1.0
        if d is drv:
            steps = max(TRACER.driver_done - getattr(fi, "first_step", 0), 1)
        else:
            steps = max(d.calls - TRACER.pre.get(d.name, 0), 1)
        return fi.parents.get(dn, 0) / steps
    sfs = []
    env_fns = []
    for dn, fs in by_driver.items():
        pers = {fi.name: per_step(fi, dn) for fi in fs}
        # reference rate = per-step calls of the fns that advance the simulation (output sim_state/done);
        # other fns are env-step only when they run at that same rate (minibatch loops can be close but differ)
        envs = [pers[f.name] for f in fs if any(r in ("sim_state", "done") for r in roles[f.name].values() if r)]
        mx = max(envs or pers.values() or [1.0])
        for fi in fs:
            per = pers[fi.name]
            if dn not in env_drivers:
                clock = "minibatch"
            elif mx > 0 and per >= 0.95 * mx and abs(per / mx - round(per / mx)) <= 0.05:  # same rate, or k calls per env step
                clock = "env_step"
            elif per <= 1.0:
                clock = "iteration"
            else:
                clock = "minibatch"
            ins = [tspec(n, *fi.in_spec[n], role_for(fi.name, n, *fi.in_spec[n], "in", fi.in_spec)) for n in fi.in_order if _keep_in(fi, n)]
            outs = [tspec(n, *fi.out_spec[n], roles[fi.name][n]) for n in fi.out_order]
            sfs.append({"name": fi.name, "where": fi.where, "clock": clock, "calls": fi.calls, "calls_recorded": cr[fi.name],
                        "calls_before_training": TRACER.pre.get(fi.name, 0), "inputs": ins, "outputs": outs})
            if clock == "env_step" and dn == (drv.name if drv else None):
                lead = next((fi.in_spec[n][1][0] for n in fi.in_order if len(fi.in_spec[n][1]) >= 1 and fi.in_spec[n][0] != "bool"
                             and fi.in_spec[n][0].startswith("float") and "param" not in n and "weight" not in n and "bias" not in n), None)
                env_fns.append((per, n_env or lead or 1))
    if env_fns:
        per, ne = min(env_fns)
        env_per_step = int(max(round(per), 1) * ne)
    else:
        env_per_step = n_env or 1
    state, seen = [], set()
    for d in drivers:
        for n in d.in_order:
            if n not in getattr(d, "state_leaves", ()):
                continue
            short = n if d.keep_names else (n.split(".", 1)[1] if "." in n and not n.startswith("self.") else n)
            if short in seen:
                continue
            seen.add(short)
            dt, sh = d.in_spec[n]
            state.append(tspec(short, dt, sh, state_role(short, dt, sh, n_env)))
    names = HUB.site_names()
    sites = []
    for key, s in HUB.sites.items():
        try:
            rel = os.path.relpath(s["file"], TRACER.root).replace(os.sep, "/")
        except ValueError:
            rel = s["file"]
        d = {"name": names[key], "kind": s["method"], "dtype": s["dtype"], "where": f"{rel}:{s['line']}", "calls": s["calls"], "draws": s["draws"]}
        if s["args"]:
            d["args"] = s["args"]
        sites.append(d)
    sites.sort(key=lambda d: d["name"])
    words = " ".join([fi.name.lower() for fi in TRACER.fns.values()] + [str(x).lower() for x in hpar])
    algo = next((a for a, keys in ALGO_KEYS if any(w in words for w in keys)), "unknown")
    f64_state = any(s["dtype"] == "f64" for s in state)
    drv_out = []
    for d in drivers:
        x = {"name": d.name, "where": d.where, "primary": d is drv}
        if d.is_loop:
            x["kind"] = "loop"
            x["outputs"] = [tspec(m, dt, sh) for m, (dt, sh) in TRACER.loop_names.items()]
        drv_out.append(x)
    spec = {"version": 1, "entry": entry, "algo_guess": algo, "fp32_ok": not f64_state, "k": int(TRACER.driver_done), "seeds": [int(seed)],
            "step_unit": "iteration", "env_per_step": env_per_step, "dims": used, "problem_size": ps, "state": state,
            "rng_sites": sites, "step_fns": sfs, "hyperparameters": _plain(hpar), "network": None, "invariants": [],
            "constants": _plain(consts), "drivers": drv_out,
            "recording": {"steps": int(TRACER.driver_done), "learning_window_from": int(TRACER.last_new), "k_after_last_new_function": int(k)}}
    return spec


def _state_args(fi):
    """dict/tree arguments that carry arrays (state): their scalars are state, not hyperparameters"""
    dicts = {n for (n, kind, _) in (fi.template or []) if kind in ("dict", "tree")}
    return {d for d in dicts if any(m.startswith(d + ".") and sh for m, (dt, sh) in fi.in_spec.items())}


def _keep_in(fi, n):
    """Constant scalar inputs are hyperparameters, not tensors."""
    vals = fi.scalars.get(f"in/{n}")
    if vals is None:
        return True
    vs = list(vals.values())
    return not all(v == vs[0] for v in vs)


def _plain(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, float) and not math.isfinite(v):
            v = str(v)
        out[k] = v
    return out


def dump_yaml(obj, path):
    try:
        import yaml

        class D(yaml.SafeDumper):
            pass

        def flow_leaf(dumper, d):
            flow = all(not isinstance(v, (dict, list)) or (isinstance(v, list) and all(not isinstance(x, (dict, list)) for x in v)) for v in d.values()) and len(d) <= 8
            return dumper.represent_mapping("tag:yaml.org,2002:map", d.items(), flow_style=flow)

        def flow_list(dumper, l):
            return dumper.represent_sequence("tag:yaml.org,2002:seq", l, flow_style=all(not isinstance(x, (dict, list)) for x in l))
        D.add_representer(dict, flow_leaf)
        D.add_representer(list, flow_list)
        text = yaml.dump(obj, Dumper=D, sort_keys=False, width=200)
    except ImportError:
        text = json.dumps(obj, indent=1)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# recorded by harness/shim/tfa_record.py\n" + text)


# ------------------------------------------------------------------------------------------ diagnosis
def diagnose(entry_file):
    """No training step found: say what was seen and what the recorder needs."""
    arr = [f for f in TRACER.fns.values() if f.is_arr]
    rep = [f"{f.name} ({f.where}, {f.calls} calls)" for f in sorted(arr, key=lambda f: -f.calls)[:6]]
    cands = []
    codes = [f.code for f in TRACER.fns.values()]
    try:
        codes.append(compile(open(entry_file, "rb").read(), os.path.abspath(entry_file), "exec"))
    except Exception:  # noqa: BLE001
        pass
    for code in codes:
        L = training_loop(code)
        if L is not None:
            try:
                rel = os.path.relpath(code.co_filename, TRACER.root).replace(os.sep, "/")
            except ValueError:
                rel = code.co_filename
            calls = sorted(n for n in _called_names(L.node))
            cands.append({"loop": f"{qualname(code)}#L{L.start}", "where": f"{rel}:{L.start}-{L.end}", "calls": calls[:12]})
    cands.sort(key=lambda c: -len(c["calls"]))
    if not arr:
        why = "no user function was called with array arguments (numpy arrays or torch tensors)"
    else:
        why = "no user function with array arguments was called repeatedly from a training loop"
    need = ("the training loop must call at least one user function that takes the simulation/network arrays "
            "(e.g. state = env_step(state, action), logits = policy(params, obs), params = update(params, batch)); "
            "code written inline in the loop body has no boundary to record. Move the per-step work into such "
            "functions, or name the step with --driver <function> or --driver <function>#L<loop line>")
    msg = {"error": "no training step found", "why": why, "array_functions_seen": rep, "training_loop_candidates": cands[:3], "needs": need}
    text = [f"tfa_record: no training step found: {why}."]
    if rep:
        text.append("  array functions seen: " + "; ".join(rep))
    for c in cands[:3]:
        text.append(f"  training loop candidate: {c['loop']} at {c['where']} calls {', '.join(c['calls']) or 'nothing'}")
    text.append("  needs: " + need)
    return msg, "\n".join(text)


# ------------------------------------------------------------------------------------------ finalize
class Recorder:
    def __init__(self, a):
        self.a = a
        self.done = False
        self.hp = {}
        self.entry = []
        self.entry_file = None

    def step_fns(self):
        drivers = TRACER.drivers
        fns = [fi for fi in TRACER.fns.values() if fi.is_arr and fi not in drivers and fi.rec]
        if drivers:
            names = {d.name for d in drivers}
            return [fi for fi in fns if names & set(fi.parents)]
        return [fi for fi in fns if "<root>" in fi.parents]

    def fail(self):
        msg, text = diagnose(self.entry_file or "")
        sys.stdout.flush()
        print(text, file=sys.stderr, flush=True)
        try:
            with open(os.path.join(self.a.out, "record_error.json"), "w") as f:
                json.dump(msg, f, indent=1)
        except OSError:
            pass

    def finalize(self):
        if self.done:
            return
        self.done = True
        a = self.a
        sp = TRACER.spill
        sfs = self.step_fns()
        if TRACER.driver is None or not sfs:
            TRACER.to_measure()
            sp.close()
            self.fail()
            return
        hseed = self.hp.get("seed")
        if HUB.seed_override is not None:
            seed = HUB.seed_override
        elif isinstance(hseed, int) and not isinstance(hseed, bool):
            seed = hseed  # the reference's --seed (generators may be seeded with values derived from it)
        else:
            seed = (HUB.seeds_seen[0] if HUB.seeds_seen else 0) or 0
        cr = {}
        names = []
        for fi in sfs:
            n = 0
            while n in fi.rec:
                n += 1
            cr[fi.name] = n
            pref = fi.name + "/"
            for t in list(sp.index):
                if t.startswith(pref) and int(t.rsplit("@", 1)[1]) < n:
                    names.append(t)
            for t, vals in fi.scalars.items():
                if t.startswith("const/"):
                    continue
                vs = list(vals.values())
                if t.startswith("in/") and vs and all(v == vs[0] for v in vs):
                    continue
                for c, v in vals.items():
                    if c < n:
                        nm = f"{fi.name}/{t}@{c}"
                        sp.add(nm, np.asarray(v, dtype=scalar_dtype(v)))
                        names.append(nm)
        loop = None
        if TRACER.driver.is_loop:
            pref = TRACER.driver.name + "/"
            for t in list(sp.index):
                if t.startswith(pref) and int(t.rsplit("@", 1)[1]) < TRACER.loop_rec:
                    names.append(t)
            loop = {"name": TRACER.driver.name, "iters": TRACER.loop_rec, "locals": TRACER.loop_names, "lists": sorted(TRACER.loop_lists)}
        truth = a.truth_out or os.path.join(a.out, "truth", f"seed{seed}.safetensors")
        sp.write(truth, names, {"seed": str(seed), "k": str(TRACER.driver_done)})
        # rng
        sn = HUB.site_names()
        rt = {}
        for key, per in HUB.data.items():
            for c, arrs in sorted(per.items()):
                rt[f"{sn[key]}@{c}"] = np.concatenate(arrs)
        meta = {"sites": [{"name": sn[k_], "fn": k_[0], "method": k_[1], "line": k_[2]} for k_ in HUB.sites], "seed": str(seed)}
        if a.inject_rng and HUB.inject is not None:
            meta["sites"] = json.loads(HUB.inject.meta.get("sites", "[]"))
            meta["exhausted"] = sorted(HUB.exhausted)
        rng_out = a.rng_out or os.path.join(a.out, "rng", f"seed{seed}.safetensors")
        if not a.inject_rng:
            write_st(rng_out, rt, meta)
        if a.spec:
            tm = {}
            for fi in sfs:
                consts = {t[6:]: list(v.values())[0] for t, v in fi.scalars.items() if t.startswith("const/")}
                const_in = {}
                for t, vals in fi.scalars.items():
                    vs = list(vals.values())
                    if t.startswith("in/") and vs and all(v == vs[0] for v in vs):
                        const_in[t[3:]] = vs[0]
                tm[fi.name] = {"file": os.path.abspath(fi.file), "module": fi.module, "qualname": fi.name, "template": fi.template,
                               "consts": consts, "const_in": const_in,
                               "const_calls": {t[6:]: dict(v) for t, v in fi.scalars.items() if t.startswith("const/")}, "ret_kind": fi.ret_kind, "calls_recorded": cr[fi.name],
                               "in_order": fi.in_order, "out_order": fi.out_order, "skeleton": fi.skeleton, "tmeta": fi.tmeta,
                               "in_spec": fi.in_spec, "out_spec": fi.out_spec}
            with open(os.path.join(os.path.dirname(truth), "calls.pkl"), "wb") as f:
                pickle.dump({"entry": self.entry, "root": TRACER.root, "fns": tm, "pre": TRACER.pre, "bases": TRACER.bases,
                             "drivers": [d.name for d in TRACER.drivers], "loop": loop}, f)
            consts = {}
            for fi in TRACER.fns.values():
                g = sys.modules.get(fi.module).__dict__ if fi.module in sys.modules else (self.main_globals or {}) if fi.module == "__main__" else {}
                for n, v in g.items():
                    if n.isupper() and is_scalar(v):
                        consts[n] = v.item() if isinstance(v, np.generic) else v
            spec = build_spec(self.entry, self.a.k, seed, sfs, self.hp, consts, cr)
            dump_yaml(spec, os.path.join(a.out, "spec.yaml"))
        sp.close()
        if a.done_file:
            os.makedirs(os.path.dirname(a.done_file) or ".", exist_ok=True)
            with open(a.done_file, "w") as f:
                f.write(json.dumps({"k": TRACER.driver_done, "seed": seed, "step_fns": [fi.name for fi in sfs],
                                    "driver": TRACER.driver.name if TRACER.driver else None,
                                    "drivers": [d.name for d in TRACER.drivers], "driver_given": bool(getattr(TRACER, "driver_given", False)), "max_mb_per_fn": TRACER.budget / (1 << 20), "learning_window_from": TRACER.last_new, "t": time.time()}) + "\n")
        TRACER.to_measure()
        if a.stop_after_k:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)

    main_globals = None


def _capture_argparse(rec):
    orig = argparse.ArgumentParser.parse_known_args

    def pk(self, args=None, namespace=None):
        ns, rest = orig(self, args, namespace)
        if not rec.hp:
            rec.hp = {k: v for k, v in vars(ns).items() if is_scalar(v) or isinstance(v, str)}
        return ns, rest
    argparse.ArgumentParser.parse_known_args = pk


def split_entry(entry):
    """[python, -u, x.py, args] -> ('script', 'x.py', args) | ('module', 'pkg.mod', args)."""
    e = list(entry)
    if e and (os.path.basename(e[0]).lower().rstrip(".exe").startswith("python") or os.path.basename(e[0]).lower() in ("py", "py.exe")):
        e = e[1:]
        while e and e[0].startswith("-") and e[0] != "-m":
            e = e[1:]
    if not e:
        raise SystemExit("tfa_record: empty entry")
    if e[0] == "-m":
        return "module", e[1], e[2:]
    return "script", e[0], e[1:]


def replace_seed(argv, s):
    out = list(argv)
    for i, x in enumerate(out):
        if x == "--seed" and i + 1 < len(out):
            out[i + 1] = str(s)
            return out
        if x.startswith("--seed="):
            out[i] = f"--seed={s}"
            return out
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        print(__doc__)
        return 2
    i = argv.index("--")
    ap = argparse.ArgumentParser(prog="tfa_record.py")
    ap.add_argument("--out", default=".tfa/baseline")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--steps-file")
    ap.add_argument("--max-mb-per-fn", type=float, default=32.0)
    ap.add_argument("--driver", help="training-step function name, or <function>#L<line> for one iteration of a loop (default: detected)")
    ap.add_argument("--no-spec", dest="spec", action="store_false")
    ap.add_argument("--truth-out")
    ap.add_argument("--rng-out")
    ap.add_argument("--done-file")
    ap.add_argument("--inject-rng")
    ap.add_argument("--seed-override", type=int)
    ap.add_argument("--perturb-ulp", type=int, default=0)
    ap.add_argument("--stop-after-k", action="store_true")
    ap.add_argument("--stop-at-steps", type=int, help="end the recording after exactly N primary steps (replays)")
    ap.add_argument("--max-steps", type=int, default=100000, help="end the recording after N primary steps even if new functions keep appearing")
    a = ap.parse_args(argv[:i])
    entry = argv[i + 1:]
    if a.done_file is None and a.spec:
        a.done_file = os.path.join(a.out, "truth", "DONE")
    os.makedirs(a.out, exist_ok=True)
    try:
        os.remove(os.path.join(a.out, "record_error.json"))
    except OSError:
        pass
    kind, target, rest = split_entry(entry)
    if a.seed_override is not None:
        rest = replace_seed(rest, a.seed_override)
        HUB.seed_override = a.seed_override
    rec = Recorder(a)
    rec.entry = list(entry)
    rec.entry_file = target if kind == "script" else None
    _capture_argparse(rec)
    script_dir = os.path.dirname(os.path.abspath(target)) if kind == "script" else os.getcwd()
    TRACER.root = script_dir
    TRACER.roots = sorted({os.path.abspath(script_dir).lower() + os.sep, os.path.abspath(os.getcwd()).lower() + os.sep})
    install_rng_hooks()
    if a.inject_rng:
        HUB.load_inject(a.inject_rng)
    else:
        HUB.mode = "record"
    TRACER.k = a.k
    TRACER.stop_at = a.stop_at_steps
    TRACER.max_steps = a.max_steps
    TRACER.budget = int(a.max_mb_per_fn * (1 << 20))
    TRACER.driver_name = a.driver
    TRACER.driver_given = bool(a.driver)
    TRACER.perturb_ulp = a.perturb_ulp
    TRACER.steps_file = a.steps_file
    TRACER.spill = Spill(os.path.join(a.out, f".spill-{os.getpid()}"))
    TRACER.on_k = rec.finalize
    atexit.register(rec.finalize)
    sys.argv = [target] + list(rest)
    TRACER.start()
    if kind == "script":
        sys.path.insert(0, script_dir)
        mod = types.ModuleType("__main__")
        mod.__file__ = os.path.abspath(target)
        Recorder.main_globals = mod.__dict__
        code = compile(open(target, "rb").read(), os.path.abspath(target), "exec")
        sys.modules["__main__"] = mod
        exec(code, mod.__dict__)
    else:
        sys.path.insert(0, os.getcwd())
        runpy.run_module(target, run_name="__main__", alter_sys=True)
    rec.finalize()
    return 0


if __name__ == "__main__":
    sys.exit(main())
