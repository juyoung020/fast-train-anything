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


def target_for(dt, lowp):
    if dt not in ("float64", "float32", "float16"):
        return None
    if lowp == "auto":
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
            if info["module"] in (None, "__main__"):
                if self.root not in sys.path:
                    sys.path.insert(0, self.root)
                m = types.ModuleType("__tfa_replay__")
                m.__file__ = info["file"]
                sys.modules["__tfa_replay__"] = m
                exec(compile(open(info["file"], "rb").read(), info["file"], "exec"), m.__dict__)
                g = m
            else:
                if self.root not in sys.path:
                    sys.path.insert(0, self.root)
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
        leaves = {}
        for n in info["in_order"]:
            a = self.tensor(fname, "in", n, c)
            if a is None:
                if n in info["const_in"]:
                    a = info["const_in"][n]
                else:
                    raise KeyError(f"{fname}/in/{n}@{c} not recorded")
            elif info["in_spec"][n][1] == [] and a.ndim == 0:
                v = a.item()
                a = v
            if isinstance(a, np.ndarray) and cast is not None:
                a = cast(n, a)
            leaves[n] = a
        for n, v in info["const_in"].items():
            leaves.setdefault(n, v)
        for n, v in info["consts"].items():
            leaves.setdefault(n, v)
        args = []
        for (an, kind, payload) in info["template"]:
            if kind == "leaf":
                args.append(leaves.get(an))
            elif kind == "rng":
                args.append(R.TfaGenerator(np.random.PCG64(0)))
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
            else:
                args.append(payload)
        return args, leaves

    def run_call(self, fname, c, cast=None):
        info = self.calls["fns"][fname]
        fn, _ = self.func(info)
        args, leaves = self.build_args(fname, info, c, cast)
        R.HUB.context = {fname: c}
        R.HUB.cursor = {}
        try:
            rv = fn(*args)
        finally:
            R.HUB.context = None
        outs = {}
        if isinstance(rv, (tuple, list)) and not R.storable(rv):
            for i, v in enumerate(rv):
                outs.update(dict(R.flatten(str(i), v)))
        elif rv is not None:
            outs.update(dict(R.flatten("0", rv)))
        for n in info["out_order"]:
            if n not in outs and n in leaves:
                outs[n] = leaves[n]
        return {n: np.asarray(v) for n, v in outs.items() if n in info["out_order"]}


# ------------------------------------------------------------------------------------------ (b) lowp
def do_lowp(b, lowp):
    out = {}
    worst = {}
    skipped = {}
    for fname, info in b.calls["fns"].items():
        levels = [target_for(dt, lowp) for dt, _ in info["in_spec"].values()]
        levels = [x for x in levels if x]
        if not levels:
            level = None
        else:
            level = min(levels, key=lambda x: ORDER[x])

        def cast(n, a, info=info):
            return to_lowp(a, target_for(a.dtype.name, lowp))
        for c in range(info["calls_recorded"]):
            try:
                res = b.run_call(fname, c, cast)
            except Exception as e:  # noqa: BLE001
                skipped[fname] = f"{type(e).__name__}: {e}"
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
                    worst[f"{fname}/out/{n}"] = max(worst.get(f"{fname}/out/{n}", 0.0), d)
    path = os.path.join(b.base, "truth_lowp", f"seed{b.seed}.safetensors")
    R.write_st(path, out, {"lowp": lowp, "seed": str(b.seed)})
    # fp32_ok: one f32 step of the f64 state stays within fp32 tolerance
    f64_out = [k for k, info in b.calls["fns"].items() for n, (dt, _) in info["out_spec"].items() if dt == "float64"]
    rel = max([v for k, v in worst.items() if k.split("/")[0] in f64_out] or [0.0])
    fp32_ok = rel < 1e-3
    sp = os.path.join(b.base, "spec.yaml")
    if os.path.exists(sp):
        t = open(sp, encoding="utf-8").read()
        t = re.sub(r"(?m)^fp32_ok: .*$", f"fp32_ok: {'true' if fp32_ok else 'false'}", t, count=1)
        open(sp, "w", encoding="utf-8").write(t)
    return {"file": path, "tensors": len(out), "max_rel": max(worst.values() or [0.0]), "fp32_ok": fp32_ok, "skipped": skipped}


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
def do_l3(b):
    """Per-episode return and length from a recorded [T, n_env] reward/done pair (e.g. the GAE inputs),
    accumulated over the recorded calls in order -> truth/l3.safetensors {ep_return, ep_len}; spec invariants."""
    pick = None
    for fname, info in b.calls["fns"].items():
        ins = {n: sh for n, (dt, sh) in info["in_spec"].items()}
        r = next((n for n in info["in_order"] if n.lower().startswith("rew") and len(ins[n]) == 2), None)
        d = next((n for n in info["in_order"] if n.lower().startswith("done") and len(ins[n]) == 2), None)
        if r and d and ins[r] == ins[d]:
            pick = (fname, r, d, info["calls_recorded"])
            break
    if pick is None:
        raise RuntimeError("no [T, n_env] reward/done inputs recorded: L3 truth not derivable")
    fname, r, d, n = pick
    acc_r = acc_l = None
    rets, lens = [], []
    for c in range(n):
        rw, dn = b.tensor(fname, "in", r, c), b.tensor(fname, "in", d, c)
        if acc_r is None:
            acc_r, acc_l = np.zeros(rw.shape[1]), np.zeros(rw.shape[1], np.int64)
        for t in range(rw.shape[0]):
            acc_r += rw[t]
            acc_l += 1
            for e in np.flatnonzero(dn[t] > 0.5):
                rets.append(acc_r[e])
                lens.append(acc_l[e])
                acc_r[e], acc_l[e] = 0.0, 0
    R.write_st(os.path.join(b.base, "truth", "l3.safetensors"),
               {"ep_return": np.asarray(rets, np.float32), "ep_len": np.asarray(lens, np.float32)}, {"source": f"{fname}/in/{r},{d}"})
    sp = os.path.join(b.base, "spec.yaml")
    if os.path.exists(sp):
        t = open(sp, encoding="utf-8").read()
        inv = ("invariants:\n- {name: ep_return, kind: per_episode, text: 'sum of rewards per finished episode (from " + fname + ")'}\n"
               "- {name: ep_len, kind: per_episode, text: 'env steps per finished episode'}")
        t = re.sub(r"(?m)^invariants: \[\]$", inv, t, count=1)
        open(sp, "w", encoding="utf-8").write(t)
    return {"episodes": len(rets), "source": fname}


# ------------------------------------------------------------------------------------------ subprocess runs
def rerun(b, extra, tag):
    tmp = os.path.join(b.base, ".replay", tag)
    os.makedirs(tmp, exist_ok=True)
    driver = b.done.get("driver")
    cmd = [sys.executable, os.path.join(HERE, "tfa_record.py"), "--out", tmp, "--k", str(b.done["k"]), "--no-spec", "--stop-after-k"]
    if driver:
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


def do_heldout(b, s):
    out = os.path.join(b.base, "heldout", f"seed{s}.safetensors")
    rng = os.path.join(b.base, "rng", f"seed{s}.safetensors")
    rerun(b, ["--seed-override", str(s), "--truth-out", out, "--rng-out", rng], f"seed{s}")
    return out


def do_horizon(b, ulp):
    tmp = rerun(b, ["--inject-rng", b.rngfile, "--perturb-ulp", str(ulp),
                    "--truth-out", os.path.join(b.base, ".replay", "horizon", "truth.safetensors")], "horizon")
    got = R.StFile(os.path.join(tmp, "truth.safetensors"))
    lp = os.path.join(b.base, "truth_lowp", f"seed{b.seed}.safetensors")
    low = R.StFile(lp) if os.path.exists(lp) else None
    clocks = {}
    sp = os.path.join(b.base, "spec.yaml")
    try:
        import yaml
        spec = yaml.safe_load(open(sp, encoding="utf-8"))
        clocks = {f["name"]: f["clock"] for f in spec.get("step_fns", [])}
    except Exception:  # noqa: BLE001
        pass
    per = {}
    for fname, info in b.calls["fns"].items():
        for n in info["out_order"]:
            h = info["calls_recorded"]
            for c in range(info["calls_recorded"]):
                t = f"{fname}/out/{n}@{c}"
                if t not in b.truth or t not in got:
                    continue
                a, g = b.truth.get(t), got.get(t)
                if a.shape != g.shape:
                    h = c
                    break
                if a.dtype.kind == "f":
                    tol = 4 * np.finfo(a.dtype).eps * np.maximum(1.0, np.abs(a))
                    if low is not None and t in low:
                        tol = tol + 2 * np.abs(low.get(t).astype(np.float64) - a)
                    bad = np.any(np.abs(g.astype(np.float64) - a) > tol)
                else:
                    bad = not np.array_equal(a, g)
                if bad:
                    h = c
                    break
            per[f"{fname}/out/{n}"] = h
    env = [v for k, v in per.items() if clocks.get(k.split("/")[0]) == "env_step"]
    h = min(env or list(per.values()) or [0])
    rep = {"seed": b.seed, "perturb_ulp": ulp, "h": h, "per_name": per}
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
    if a.perturb_ulp:
        step("horizon", lambda: {k: v for k, v in do_horizon(b, a.perturb_ulp).items() if k != "per_name"})
    summary["errors"] = errors
    print(json.dumps(summary, default=str))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
