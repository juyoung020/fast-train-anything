#!/usr/bin/env python3
"""tfa_replay.py - post-measurement replays of a recorded reference (native-rebuild Task C1).

    python tfa_replay.py --base .tfa/baseline [--check-rng] [--lowp auto|f32|bf16|f16] [--seed S ...]
                         [--perturb-ulp 1] [--insensitive] [--all] [--heldout-seeds 2]

Never measured (runs after fta-prof). Uses what tfa_record.py wrote under --base:
  (a) --check-rng     re-run the entry with the recorded draws injected; must reproduce truth bit for bit
                      -> truth/replay.json
  (b) --lowp D        every recorded step-function call re-run on the same inputs at lower precision
                      (auto: f64->f32, f32->bf16) -> truth_lowp/seed<S>.safetensors (output names as truth);
                      updates spec.yaml fp32_ok
  (c) --seed S        held-out seed: full re-run recording the same names -> heldout/seed<S>.safetensors,
                      rng/seed<S>.safetensors
  (d) --perturb-ulp N recorded draws injected, initial state moved N ulp -> horizon.json (calls of the env-step
                      functions until the run leaves tolerance)
  (e) --insensitive   inputs shaken (rel 1e-3), outputs compared: calls whose outputs do not move are listed
                      in truth/insensitive.json and must not be L1 cases
The last stdout line is a JSON summary.
"""
import argparse
import importlib
import json
import os
import pickle
import re
import subprocess
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tfa_record as R  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------------------------------ precision
def bf16_round(a):
    a32 = np.asarray(a, dtype=np.float32)
    u = a32.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    out = r.view(np.float32)
    return np.where(np.isnan(a32), a32, out)


ORDER = {"float64": 3, "float32": 2, "bf16": 1, "float16": 1}


def target_for(dt, lowp, has_f64=False):
    """auto: a function with f64 inputs (simulation) runs at f32 (its f32 inputs unchanged); a function with
    only f32 inputs (networks) runs at bf16."""
    if dt not in ("float64", "float32", "float16"):
        return None
    if lowp == "auto":
        if has_f64:
            return "float32" if dt == "float64" else dt
        return {"float64": "float32", "float32": "bf16", "float16": "float16"}[dt]
    t = {"f32": "float32", "bf16": "bf16", "f16": "float16"}[lowp]
    return t if ORDER[t] < ORDER[dt] else dt


def to_lowp(a, t):
    if t is None:
        return a
    if t == "bf16":
        return bf16_round(a)
    return np.asarray(a).astype(t)


# ------------------------------------------------------------------------------------------ isolated calls
class Base:
    def __init__(self, base):
        self.base = base
        with open(os.path.join(base, "truth", "calls.pkl"), "rb") as f:
            self.calls = pickle.load(f)
        self.done = json.load(open(os.path.join(base, "truth", "DONE")))
        self.seed = self.done.get("seed", 0)
        self.truth = R.StFile(os.path.join(base, "truth", f"seed{self.seed}.safetensors"))
        rng = os.path.join(base, "rng", f"seed{self.seed}.safetensors")
        self.rngfile = rng
        self.mods = {}
        self.root = self.calls["root"]
        R.TRACER.roots = [os.path.abspath(self.root).lower() + os.sep, os.path.abspath(os.getcwd()).lower() + os.sep]
        R.install_rng_hooks()
        R.HUB.load_inject(rng)

    def func(self, info):
        key = (info["module"], info["file"])
        g = self.mods.get(key)
        if g is None:
            if self.root not in sys.path:
                sys.path.insert(0, self.root)
            if info["module"] in (None, "__main__"):
                m = types.ModuleType("__tfa_replay__")
                m.__file__ = info["file"]
                sys.modules["__tfa_replay__"] = m
                exec(compile(defs_only(open(info["file"], "rb").read(), info["file"]), info["file"], "exec"), m.__dict__)
                g = m
            else:
                g = importlib.import_module(info["module"])
            self.mods[key] = g
        obj = g
        for part in info["qualname"].split("."):
            obj = getattr(obj, part)
        return obj, g

    def tensor(self, fn, io, name, c):
        t = f"{fn}/{io}/{name}@{c}"
        return self.truth.get(t) if t in self.truth else None

    def build_args(self, fname, info, c, cast=None):
        """Recorded call -> (args list, arrays by leaf name). cast(leafname, array) may change float inputs."""
        _, g = self.func(info)
        tmeta = info.get("tmeta") or {}
        leaves = {}
        ccalls = info.get("const_calls") or {}
        top = {an: kind for an, kind, _ in info["template"]}
        for n in info["in_order"]:
            a = self.tensor(fname, "in", n, c)
            if a is None:
                if n in info["const_in"]:
                    a = info["const_in"][n]
                elif c in ccalls.get(n, {}):
                    a = ccalls[n][c]  # an argument that is an array in some calls and a constant (None) in others
                elif top.get(n) == "const":
                    continue
                else:
                    raise KeyError(f"{fname}/in/{n}@{c} not recorded")
            elif info["in_spec"][n][1] == [] and a.ndim == 0 and n not in tmeta:
                v = a.item()
                a = v
            if isinstance(a, np.ndarray) and cast is not None:
                a = cast(n, a)
            leaves[n] = a
        for n, v in info["const_in"].items():
            leaves.setdefault(n, v)
        for n, v in info["consts"].items():
            leaves.setdefault(n, v)
        trees = None
        if info.get("skeleton") is not None:
            main = g if info["module"] in (None, "__main__") else None
            trees = R.load_skeleton(info["skeleton"], leaves, main)
            for n, v in leaves.items():  # scalars inside objects: set by path
                if R.is_scalar(v) and n not in tmeta:
                    for i, (an, kind, payload) in enumerate(info["template"]):
                        if kind == "tree" and (n.startswith(an + ".")):
                            R.set_path(trees[payload], n[len(an) + 1:].split("."), v)
        args = []
        for (an, kind, payload) in info["template"]:
            if kind == "leaf":
                v = leaves.get(an)
                args.append(R.from_np(v, tmeta.get(an)) if isinstance(v, np.ndarray) else v)
            elif kind == "rng":
                args.append(R.TfaGenerator(np.random.PCG64(0)))
            elif kind == "tree":
                if trees is None:
                    raise RuntimeError(f"{fname}: argument {an} could not be pickled at record time (not replayable)")
                args.append(trees[payload])
            elif kind == "dict":
                d = {}
                for n, v in leaves.items():
                    if n.startswith(an + "."):
                        parts = n[len(an) + 1:].split(".")
                        cur = d
                        for p in parts[:-1]:
                            cur = cur.setdefault(p, {})
                        cur[parts[-1]] = v
                args.append(d)
            elif kind == "obj":
                modname, qn, consts = payload
                cls = sys.modules.get(modname) if modname != "__main__" else g
                cls = cls if cls is not None else importlib.import_module(modname)
                for p in qn.split("."):
                    cls = getattr(cls, p)
                o = cls.__new__(cls)
                o.__dict__.update(consts or {})
                for n, v in leaves.items():
                    if n.startswith("self."):
                        setattr(o, n[5:], v)
                args.append(o)
            elif an in leaves and f"{fname}/in/{an}@{c}" in self.truth:  # const in the first call, an array in this one
                v = leaves[an]
                args.append(R.from_np(v, tmeta.get(an)) if isinstance(v, np.ndarray) else v)
            elif c in ccalls.get(an, {}):
                args.append(ccalls[an][c])
            else:
                args.append(payload)
        return args, leaves

    def run_call(self, fname, c, cast=None):
        info = self.calls["fns"][fname]
        fn, _ = self.func(info)
        args, leaves = self.build_args(fname, info, c, cast)
        R.HUB.context = {fname: c}
        R.HUB.ctx_base = self.calls.get("bases", {}).get(fname, {}).get(c, {})
        R.HUB.ctx_frames = {}
        R.HUB.cursor = {}
        try:
            rv = fn(*args)
        finally:
            R.HUB.context = None
            R.HUB.ctx_frames = {}
        outs = {}
        if isinstance(rv, (tuple, list)) and not R.storable(rv):
            for i, v in enumerate(rv):
                outs.update(dict(R.walk(str(i), v)))
        elif rv is not None:
            outs.update(dict(R.walk("0", rv)))
        for (an, kind, _), v in zip(info["template"], args):
            if kind in ("dict", "tree", "obj"):
                for m, x in R.walk(an, v, 0, None, force_obj=(an == "self")):
                    if m in info["out_order"] and m not in outs:
                        outs[m] = x
        for n in info["out_order"]:
            if n not in outs and n in leaves:
                outs[n] = leaves[n]
        return {n: np.array(R.to_np(v)) for n, v in outs.items() if n in info["out_order"]}


def defs_only(src, path):
    """module source without what would start training when it is loaded for a replay: top-level loops and bare
    calls of the module's own functions (scripts that train at module level or call main() unguarded)"""
    import ast
    tree = ast.parse(src, path)
    own = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    tree.body = [n for n in tree.body if not isinstance(n, (ast.For, ast.While, ast.AsyncFor))
                 and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                          and n.value.func.id in own)]
    return tree


# ------------------------------------------------------------------------------------------ (b) lowp
def do_lowp(b, lowp):
    out = {}
    worst = {}
    skipped = {}
    demoted = set()  # functions whose f64 array inputs were run at f32 (and every call replayed)
    for fname, info in b.calls["fns"].items():
        has_f64 = any(dt == "float64" and sh != [] for dt, sh in info["in_spec"].values())
        levels = [target_for(dt, lowp, has_f64) for dt, _ in info["in_spec"].values()]
        levels = [x for x in levels if x]
        if not levels:
            level = None
        else:
            level = min(levels, key=lambda x: ORDER[x])

        def cast(n, a, info=info, has_f64=has_f64, fname=fname):
            r = to_lowp(a, target_for(a.dtype.name, lowp, has_f64))
            if a.dtype == np.float64 and a.ndim and getattr(r, "dtype", None) == np.float32:
                demoted.add(fname)  # this call really ran with f64 state at f32
            return r
        for c in range(info["calls_recorded"]):
            try:
                res = b.run_call(fname, c, cast)
            except Exception as e:  # noqa: BLE001
                skipped[fname] = f"{type(e).__name__}: {e}"
                demoted.discard(fname)
                break
            for n, v in res.items():
                dt = info["out_spec"][n][0]
                if v.dtype.kind == "f" and level is not None:
                    v = to_lowp(v, level)
                v = np.asarray(v).astype(dt)
                out[f"{fname}/out/{n}@{c}"] = v
                hi = b.tensor(fname, "out", n, c)
                if hi is not None and hi.dtype.kind == "f" and hi.size:
                    d = float(np.max(np.abs(v.astype(np.float64) - hi)) / max(float(np.max(np.abs(hi))), 1e-30))
                    worst.setdefault(f"{fname}/out/{n}", []).append(d)
    path = os.path.join(b.base, "truth_lowp", f"seed{b.seed}.safetensors")
    R.write_st(path, out, {"lowp": lowp, "seed": str(b.seed)})
    # fp32_ok: one f32 step of the f64 state stays within fp32 tolerance
    # fp32_ok: one f32 step of every f64-producing function stays within 1e-4 of the tensor scale (p99 over calls;
    # rare branch flips such as contact on/off are not a precision problem)
    # (only functions with f64 array inputs ran at f32; f64 outputs of f32 networks are upcasts, not f64 state)
    # only functions that actually ran at f32 count: an f64 output of a function that got no f64 array input
    # (an f32 network upcasting, a python-float loss) or whose replay was skipped says nothing about fp32
    f64_out = {k for k in demoted for n, (dt, _) in b.calls["fns"][k]["out_spec"].items() if dt == "float64"}
    p99 = {k: float(np.percentile(v, 99)) for k, v in worst.items()}
    rel = max([v for k, v in p99.items() if k.split("/")[0] in f64_out] or [0.0])
    fp32_ok = rel < 1e-4
    sp = os.path.join(b.base, "spec.yaml")
    if os.path.exists(sp):
        t = open(sp, encoding="utf-8").read()
        t = re.sub(r"(?m)^fp32_ok: .*$", f"fp32_ok: {'true' if fp32_ok else 'false'}", t, count=1)
        open(sp, "w", encoding="utf-8").write(t)
    return {"file": path, "tensors": len(out), "p99_rel": max(p99.values() or [0.0]), "f64_p99_rel": rel, "fp32_ok": fp32_ok, "skipped": skipped,
            "f64_p99_by_output": {k: v for k, v in p99.items() if k.split("/")[0] in f64_out}, "ran_f32": sorted(f64_out)}


# ------------------------------------------------------------------------------------------ (e) insensitive
def do_insensitive(b, per_fn=8, rel=1e-3):
    rs = np.random.default_rng(1234)
    checked, insens = {}, {}
    for fname, info in b.calls["fns"].items():
        n = info["calls_recorded"]
        if n == 0:
            continue
        cs = sorted(set(np.linspace(0, n - 1, min(per_fn, n)).astype(int).tolist()))

        def shake(name, a):
            if a.dtype.kind != "f" or a.size == 0:
                return a
            sd = float(np.std(a)) if a.size > 1 else 0.0
            noise = rs.standard_normal(a.shape)
            return (a + rel * (np.abs(a) + sd) * noise).astype(a.dtype)
        for c in cs:
            try:
                ref = b.run_call(fname, c)
                got = b.run_call(fname, c, shake)
            except Exception:  # noqa: BLE001
                break
            checked.setdefault(fname, []).append(c)
            moved = False
            for k, r in ref.items():
                g = got.get(k)
                if g is None or g.shape != r.shape:
                    moved = True
                    break
                if r.dtype.kind == "f":
                    tol = 4 * np.finfo(r.dtype).eps * np.maximum(1.0, np.abs(r))
                    if np.any(np.abs(g.astype(np.float64) - r) > tol):
                        moved = True
                        break
                elif not np.array_equal(g, r):
                    moved = True
                    break
            if not moved:
                insens.setdefault(fname, []).append(c)
    cases = [f"{f}@{c}" for f, cs in insens.items() for c in cs]
    rep = {"rel_perturbation": rel, "checked": checked, "insensitive": insens, "cases": cases,
           "by_fn": {f: len(insens.get(f, [])) / len(cs) for f, cs in checked.items()},
           "note": "calls listed here barely depend on their inputs; do not use them as L1 cases"}
    with open(os.path.join(b.base, "truth", "insensitive.json"), "w") as f:
        json.dump(rep, f, indent=1)
    return {"insensitive_calls": len(cases), "fns": sorted(insens)}


# ------------------------------------------------------------------------------------------ (f) L3 truth
def load_spec(b):
    try:
        import yaml
        return yaml.safe_load(open(os.path.join(b.base, "spec.yaml"), encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return {}


def do_l3(b, out=None):
    """Per-episode return and length -> truth/l3.safetensors {ep_return, ep_len}; spec invariants.
    Preferred source: per env step, a float [n_env] reward output of a simulation function (one that outputs
    sim state, or is named *reward*) paired with the `done` input of the reset function; else a recorded
    [T, n_env] reward/done pair (e.g. GAE inputs); else episode lengths only."""
    spec = load_spec(b)
    fns = b.calls["fns"]
    pre = b.calls.get("pre", {})
    n_env = (spec.get("problem_size") or {}).get("n_env")
    sf = {f["name"]: f for f in spec.get("step_fns", [])}
    env = [n for n, f in sf.items() if f.get("clock") == "env_step" and n in fns]

    def lead(info, n):
        sh = info["in_spec"].get(n, info["out_spec"].get(n, (None, [])))[1]
        return sh[0] if len(sh) == 1 else None
    done_src = None
    for fn in env:
        info = fns[fn]
        for n in info["in_order"]:
            if n.lower().startswith("done") and info["in_spec"][n][0] == "bool" and (n_env is None or lead(info, n) == n_env):
                done_src = (fn, n)
                break
        if done_src:
            break
    rew_src = None
    for fn in env:
        outs = {o["name"]: o for o in sf[fn].get("outputs", [])}
        sim = any(o.get("role") == "sim_state" for o in outs.values()) or "reward" in fn.lower()
        if not sim:
            continue
        for n in fns[fn]["out_order"]:
            dt, sh = fns[fn]["out_spec"][n]
            if dt.startswith("float") and len(sh) == 1 and (n_env is None or sh[0] == n_env) and outs.get(n, {}).get("role") is None:
                rew_src = (fn, n)
                break
        if rew_src:
            break
    rets, lens, source = [], [], None

    def episodes(pairs):
        """pairs: per env step (reward [n] or None, done [n]) -> finished episodes' returns and lengths"""
        acc_r = acc_l = None
        r_out, l_out = [], []
        for rw, dn_ in pairs:
            if acc_l is None:
                acc_r, acc_l = np.zeros(dn_.shape[0]), np.zeros(dn_.shape[0], np.int64)
            if rw is not None:
                acc_r += rw
            acc_l += 1
            for e in np.flatnonzero(dn_ > 0.5):
                r_out.append(acc_r[e])
                l_out.append(acc_l[e])
                acc_r[e], acc_l[e] = 0.0, 0
        return r_out, l_out

    def last(n):
        return n.split(".")[-1].lower()
    if done_src and rew_src:
        (dfn, dn), (rfn, rn) = done_src, rew_src
        off = pre.get(dfn, 0) - pre.get(rfn, 0)

        def gen():
            for c in range(fns[rfn]["calls_recorded"]):
                if c + off >= fns[dfn]["calls_recorded"] or c + off < 0:
                    return
                rw, dn_ = b.tensor(rfn, "out", rn, c), b.tensor(dfn, "in", dn, c + off)
                if rw is None or dn_ is None:
                    return
                yield rw, dn_
        rets, lens = episodes(gen())
        source = f"{rfn}/out/{rn} + {dfn}/in/{dn} (offset {off})"
    if not rets:
        # one env-step function returning both the reward [n] and the done flags [n] (env.step())
        for fn in env:
            outs = {o["name"]: o for o in sf[fn].get("outputs", [])}
            info = fns[fn]
            d = next((n for n in info["out_order"] if outs.get(n, {}).get("role") == "done" and len(info["out_spec"][n][1]) == 1), None)
            r = next((n for n in info["out_order"] if info["out_spec"][n][0].startswith("float") and len(info["out_spec"][n][1]) == 1
                      and outs.get(n, {}).get("role") is None and (d is None or info["out_spec"][n][1] == info["out_spec"][d][1])), None)
            if d and r:
                rets, lens = episodes((b.tensor(fn, "out", r, c), b.tensor(fn, "out", d, c)) for c in range(info["calls_recorded"])
                                      if b.tensor(fn, "out", d, c) is not None)
                source = f"{fn}/out/{r},{d}"
                break
    if not rets:
        # a recorded [T, n] reward/done pair (e.g. GAE inputs)
        for fname, info in fns.items():
            ins = {n: sh for n, (dt, sh) in info["in_spec"].items()}
            r = next((n for n in info["in_order"] if last(n).startswith("rew") and len(ins[n]) == 2), None)
            d = next((n for n in info["in_order"] if last(n).startswith("done") and len(ins[n]) == 2), None)
            if not (r and d and ins[r] == ins[d]):
                continue

            def gen(fname=fname, r=r, d=d, info=info):
                for c in range(info["calls_recorded"]):
                    rw, dn_ = b.tensor(fname, "in", r, c), b.tensor(fname, "in", d, c)
                    for t in range(rw.shape[0]):
                        yield rw[t], dn_[t]
            rets, lens = episodes(gen())
            source = f"{fname}/in/{r},{d}"
            break
    loop = b.calls.get("loop")
    if not lens and loop:
        # loop driver: the loop's locals at every iteration end ([T, n] done flags, lists of finished-episode returns)
        locs = loop["locals"]
        it = range(loop["iters"])
        name = loop["name"]

        def get(v, i):
            return b.tensor(name, "out", v, i)
        d = next((v for v, (dt, sh) in locs.items() if last(v).startswith("done") and len(sh) == 2), None)
        r = next((v for v, (dt, sh) in locs.items() if last(v).startswith("rew") and len(sh) == 2 and d and sh == locs[d][1]), None)
        if d:
            rr, ll = episodes((None if r is None else get(r, i)[t], get(d, i)[t]) for i in it if get(d, i) is not None for t in range(locs[d][1][0]))
            lens = ll
            if r:
                rets = rr
            source = f"{name}/out/{d}" + (f",{r}" if r else "")
        if not rets:
            lst = next((v for v, (dt, sh) in locs.items() if v in loop.get("lists", ()) and re.search(r"(ret|return|reward|score|finish|episode)", last(v))
                        and all(get(v, i) is not None for i in it)), None)
            if lst:
                prev = None
                for i in it:
                    x = get(lst, i)
                    if prev is not None and x.size >= prev.size and np.array_equal(x[:prev.size], prev):
                        rets += x[prev.size:].tolist()  # accumulated over iterations: only the new tail
                    else:
                        rets += x.tolist()
                    prev = x
                source = (source + " + " if source else "") + f"{name}/out/{lst}"
    tensors = {}
    inv = []
    if rets:
        tensors["ep_return"] = np.asarray(rets, np.float32)
        inv.append("- {name: ep_return, kind: per_episode, text: 'sum of rewards per finished episode'}")
    if lens:
        tensors["ep_len"] = np.asarray(lens, np.float32)
        inv.append("- {name: ep_len, kind: per_episode, text: 'env steps per finished episode'}")
    if not tensors:
        raise RuntimeError("no reward/done source and no finished episode recorded: L3 truth not derivable "
                           "(record longer: tfa baseline --k <more steps>)")
    R.write_st(out or os.path.join(b.base, "truth", "l3.safetensors"), tensors, {"source": source or ""})
    if out:
        return {"episodes": len(lens), "source": source}
    sp = os.path.join(b.base, "spec.yaml")
    if os.path.exists(sp):
        t = open(sp, encoding="utf-8").read()
        t = re.sub(r"(?m)^invariants: \[\]$", "invariants:\n" + "\n".join(inv), t, count=1)
        open(sp, "w", encoding="utf-8").write(t)
    return {"episodes": len(lens), "source": source}


# ------------------------------------------------------------------------------------------ subprocess runs
def rerun(b, extra, tag):
    tmp = os.path.join(b.base, ".replay", tag)
    os.makedirs(tmp, exist_ok=True)
    driver = b.done.get("driver")
    cmd = [sys.executable, os.path.join(HERE, "tfa_record.py"), "--out", tmp, "--k", str(b.done["k"]), "--stop-at-steps", str(b.done["k"]),
           "--no-spec", "--stop-after-k"]
    if b.done.get("max_mb_per_fn"):  # same per-function byte budget -> the same calls recorded
        cmd += ["--max-mb-per-fn", str(b.done["max_mb_per_fn"])]
    # the replay must record the same calls as the original: name the driver only when the original was told it
    # (an auto-detected driver is found again by the same detection; naming it changes which calls are recorded
    # before detection, so per-function byte budgets run out at other call indices)
    given = b.done.get("driver_given", True)
    if driver and "#L" not in driver and given:
        cmd += ["--driver", driver]
    cmd += extra + ["--"] + list(b.calls["entry"])
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{tag}: exit {p.returncode}: {p.stderr[-800:]}")
    return tmp


def do_check_rng(b):
    tmp = rerun(b, ["--inject-rng", b.rngfile, "--truth-out", os.path.join(b.base, ".replay", "rng", "truth.safetensors")], "rng")
    got = R.StFile(os.path.join(tmp, "truth.safetensors"))
    first, n = None, 0
    for name in b.truth.names():
        n += 1
        if name not in got:
            first = first or {"name": name, "why": "missing in replay"}
            continue
        a, g = b.truth.get(name), got.get(name)
        if a.shape != g.shape or a.tobytes() != g.tobytes():
            first = first or {"name": name, "why": "values differ"}
    rep = {"identical": first is None, "compared": n, "first_diff": first}
    with open(os.path.join(b.base, "truth", "replay.json"), "w") as f:
        json.dump(rep, f, indent=1)
    return rep


def do_l3_heldout(b):
    """L3 statistics of every held-out recording -> heldout/l3_seed<S>.safetensors: the reference's own
    seed-to-seed spread, which L3 needs to tell a different RNG stream from a different algorithm."""
    d = os.path.join(b.base, "heldout")
    res = {}
    keep = b.truth
    try:
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            m = re.fullmatch(r"seed(\d+)\.safetensors", f)
            if not m:
                continue
            b.truth = R.StFile(os.path.join(d, f))
            res[f] = do_l3(b, out=os.path.join(d, f"l3_seed{m.group(1)}.safetensors"))
    finally:
        b.truth = keep
    return res


def do_heldout(b, s):
    out = os.path.join(b.base, "heldout", f"seed{s}.safetensors")
    rng = os.path.join(b.base, "rng", f"seed{s}.safetensors")
    rerun(b, ["--seed-override", str(s), "--truth-out", out, "--rng-out", rng], f"seed{s}")
    return out


def do_horizon(b, ulp):
    """Recorded draws injected, the primary driver's float state moved `ulp` ulp of f32 (the native precision) at its
    first call. h = env-step calls after that point until an env-step output leaves
    2*|lowp - hi| + 4 * eps_f32 * max|hi| (tensor scale, so near-zero elements do not count); integer and bool
    outputs must match exactly. Calls made before training (initial reset) are not counted."""
    tmp = rerun(b, ["--inject-rng", b.rngfile, "--perturb-ulp", str(ulp),
                    "--truth-out", os.path.join(b.base, ".replay", "horizon", "truth.safetensors")], "horizon")
    got = R.StFile(os.path.join(tmp, "truth.safetensors"))
    lp = os.path.join(b.base, "truth_lowp", f"seed{b.seed}.safetensors")
    low = R.StFile(lp) if os.path.exists(lp) else None
    spec = load_spec(b)
    # the simulation core: env-step functions that output simulation state or done flags (policy networks
    # shared between acting and learning are not trajectory state)
    clocks = {f["name"]: f["clock"] for f in spec.get("step_fns", [])
              if any(o.get("role") in ("sim_state", "done") for o in f.get("outputs", []))}
    pre = b.calls.get("pre", {})
    eps = float(np.finfo(np.float32).eps)
    per = {}
    for fname, info in b.calls["fns"].items():
        if clocks.get(fname) != "env_step":
            continue
        c0 = pre.get(fname, 0)
        for n in info["out_order"]:
            h = info["calls_recorded"] - c0
            for c in range(c0, info["calls_recorded"]):
                t = f"{fname}/out/{n}@{c}"
                if t not in b.truth or t not in got:
                    h = c - c0
                    break
                a, g = b.truth.get(t), got.get(t)
                if a.shape != g.shape:
                    bad = True
                elif a.dtype.kind == "f":
                    tol = 4 * eps * float(np.max(np.abs(a))) if a.size else 0.0
                    if low is not None and t in low:
                        tol = tol + 2 * np.abs(low.get(t).astype(np.float64) - a)
                    bad = bool(np.any(np.abs(g.astype(np.float64) - a) > tol))
                else:
                    bad = not np.array_equal(a, g)
                if bad:
                    h = c - c0
                    break
            per[f"{fname}/out/{n}"] = int(h)
    h = min(per.values()) if per else 0
    rep = {"seed": b.seed, "perturb_ulp": ulp, "perturb_dtype": "f32", "h": h, "unit": "env-step calls after the perturbation",
           "per_name": per}
    return horizon_lowp(b, rep)


def horizon_lowp(b, rep):
    """A one-off perturbation of the initial state underestimates how fast rounding that differs in every op
    (a native build at the low precision) leaves the trajectory: the reference's own low-precision re-run
    (truth_lowp) is that case. h_lowp = first env-step call where an integer/bool output of an env-clock
    function (actions, done flags, counters) differs between truth and truth_lowp; h = min(h_perturb, h_lowp)."""
    lp = os.path.join(b.base, "truth_lowp", f"seed{b.seed}.safetensors")
    rep.setdefault("h_perturb", rep.get("h", 0))
    if os.path.exists(lp):
        low = R.StFile(lp)
        spec = load_spec(b)
        env = {f["name"] for f in spec.get("step_fns", []) if f.get("clock") == "env_step"}
        pre = b.calls.get("pre", {})
        hl = None
        per = {}
        for fname, info in b.calls["fns"].items():
            if fname not in env:
                continue
            c0 = pre.get(fname, 0)
            for n in info["out_order"]:
                for c in range(c0, info["calls_recorded"]):
                    t = f"{fname}/out/{n}@{c}"
                    if t not in b.truth or t not in low:
                        break
                    a = b.truth.get(t)
                    if a.dtype.kind == "f":
                        break
                    if not np.array_equal(a, low.get(t)):
                        per[f"{fname}/out/{n}"] = c - c0
                        hl = c - c0 if hl is None else min(hl, c - c0)
                        break
        if hl is not None:
            rep["h_lowp"] = hl
            rep["per_name_lowp"] = per
            rep["h"] = min(rep["h_perturb"], hl)
    with open(os.path.join(b.base, "horizon.json"), "w") as f:
        json.dump(rep, f, indent=1)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tfa_replay.py")
    ap.add_argument("--base", default=".tfa/baseline")
    ap.add_argument("--check-rng", action="store_true")
    ap.add_argument("--lowp", choices=["auto", "f32", "bf16", "f16"])
    ap.add_argument("--seed", type=int, action="append", default=[])
    ap.add_argument("--heldout-seeds", type=int, default=0, help="seeds recorded_seed+1 .. +N")
    ap.add_argument("--horizon-lowp", action="store_true", help="only fold the low-precision re-run's divergence into an existing horizon.json")
    ap.add_argument("--l3-heldout", action="store_true", help="only (re)derive heldout/l3_seed<S>.safetensors from existing held-out recordings")
    ap.add_argument("--perturb-ulp", type=int, default=0)
    ap.add_argument("--insensitive", action="store_true")
    ap.add_argument("--all", action="store_true", help="--check-rng --lowp auto --heldout-seeds 2 --perturb-ulp 1 --insensitive")
    a = ap.parse_args(argv)
    if a.all:
        a.check_rng, a.insensitive = True, True
        a.lowp = a.lowp or "auto"
        a.heldout_seeds = a.heldout_seeds or 2
        a.perturb_ulp = a.perturb_ulp or 1
    b = Base(a.base)
    summary = {}
    errors = {}

    def step(name, f):
        try:
            summary[name] = f()
        except Exception as e:  # noqa: BLE001
            errors[name] = f"{type(e).__name__}: {e}"
    if a.lowp:
        step("lowp", lambda: do_lowp(b, a.lowp))
    if a.lowp or a.all:
        step("l3", lambda: do_l3(b))
    if a.insensitive:
        step("insensitive", lambda: do_insensitive(b))
    if a.check_rng:
        step("replay", lambda: do_check_rng(b))
    seeds = list(a.seed) + [b.seed + i for i in range(1, a.heldout_seeds + 1)]
    if seeds:
        step("heldout", lambda: [do_heldout(b, s) for s in seeds])
    if a.horizon_lowp:
        step("horizon_lowp", lambda: horizon_lowp(b, json.load(open(os.path.join(b.base, "horizon.json")))))
    if seeds or a.l3_heldout:
        step("l3_heldout", lambda: do_l3_heldout(b))
    if a.perturb_ulp:
        step("horizon", lambda: {k: v for k, v in do_horizon(b, a.perturb_ulp).items() if k != "per_name"})
    summary["errors"] = errors
    print(json.dumps(summary, default=str))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
