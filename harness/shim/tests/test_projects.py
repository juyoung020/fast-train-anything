"""Shim on code real users write: the eval projects under evals/projects (PyTorch PPO, class-based env/agent,
legacy global RNGs, one-big-function loop). Each is recorded for a few steps and replayed (RNG check + lowp).
python -m pytest harness/shim/tests/test_projects.py -q"""
import json
import os
import subprocess
import sys

import pytest
import yaml

SHIM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.join(SHIM, "..", "..", "evals", "projects")
sys.path.insert(0, SHIM)
import tfa_record as R  # noqa: E402

K = 3


def record(tmp, name, iters=6, extra=()):
    out = str(tmp / name)
    cwd = os.path.join(PROJ, name)
    p = subprocess.run([sys.executable, os.path.join(SHIM, "tfa_record.py"), "--out", out, "--k", str(K), "--stop-after-k", *extra,
                        "--", sys.executable, "train.py", "--seed", "0", "--iters", str(iters), "--quiet"],
                       cwd=cwd, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
    r = subprocess.run([sys.executable, os.path.join(SHIM, "tfa_replay.py"), "--base", out, "--check-rng", "--lowp", "auto"],
                       cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    summary = json.loads(r.stdout.strip().splitlines()[-1])
    rep = json.load(open(os.path.join(out, "truth", "replay.json")))
    sp = yaml.safe_load(open(os.path.join(out, "spec.yaml"), encoding="utf-8"))
    return out, summary, rep, sp


def step_names(sp):
    return {x["name"] for x in sp["step_fns"]}


def test_torch_ppo_nn_optim_torch_rng(tmp_path):
    pytest.importorskip("torch")
    # nn.Module subclass (walked while Module.__init__ runs), torch.optim.Adam, Categorical sampling, randperm;
    # get_action_and_value(x, action=None) is called with action None and with a tensor
    out, s, rep, sp = record(tmp_path, "torch_ppo", )
    assert rep["identical"], rep
    assert {"env_step", "Agent.get_action_and_value", "ppo_loss"} <= step_names(sp)
    assert any(x["kind"] == "multinomial" for x in sp["rng_sites"]) and any(x["kind"] == "randperm" for x in sp["rng_sites"])
    assert not s["lowp"]["skipped"], s["lowp"]["skipped"]
    assert s["lowp"]["ran_f32"] == [] and sp["fp32_ok"] is True  # all-f32 reference: nothing to demote


def test_class_based_env_and_agent(tmp_path):
    out, s, rep, sp = record(tmp_path, "class_ppo")
    assert rep["identical"], rep
    assert {"CartPoleVecEnv.step", "PPOAgent.act", "PPOAgent.loss_grads", "Adam.step"} <= step_names(sp)
    # loss_grads returns a python-float loss (f64) from f32 inputs: it never ran at f32 and must not decide fp32_ok
    assert s["lowp"]["ran_f32"] == ["CartPoleVecEnv.step"], s["lowp"]
    assert s["lowp"]["fp32_ok"] is True and sp["fp32_ok"] is True


def test_legacy_numpy_and_python_random(tmp_path):
    # tiny per-function byte budget: forward stops recording mid-run; the RNG replay must stop at the same call
    out, s, rep, sp = record(tmp_path, "legacy_rng_ppo", extra=["--max-mb-per-fn", "0.25"])
    assert rep["identical"], rep
    kinds = {x["kind"] for x in sp["rng_sites"]}
    assert {"randn", "uniform", "random", "shuffle", "randint"} <= kinds, kinds
    done = json.load(open(os.path.join(out, "truth", "DONE")))
    assert done["driver_given"] is False and done["max_mb_per_fn"] == 0.25
    assert set(s["lowp"]["ran_f32"]) >= {"physics_step"} and not s["lowp"]["skipped"]


def test_one_big_function_loop(tmp_path):
    out, s, rep, sp = record(tmp_path, "bigloop_ppo")
    assert rep["identical"], rep
    assert "cartpole_step" in step_names(sp)


def test_inline_loop_says_what_is_needed(tmp_path):
    src = tmp_path / "inline.py"
    src.write_text("import numpy as np\nrng = np.random.default_rng(0)\nx = np.zeros(4)\n"
                   "for i in range(50):\n    x = x + rng.standard_normal(4)\n")
    p = subprocess.run([sys.executable, os.path.join(SHIM, "tfa_record.py"), "--out", str(tmp_path / "o"), "--k", "2", "--",
                        sys.executable, str(src)], cwd=str(tmp_path), capture_output=True, text=True)
    msg = p.stdout + p.stderr
    assert "no training step found" in msg and "--driver" in msg, msg[-2000:]


def test_walk_module_before_init():
    torch = pytest.importorskip("torch")

    class M(torch.nn.Module):
        pass
    m = M.__new__(M)  # what a tracer sees at the start of M.__init__
    assert R.walk("self", m) == [("self", m)]
    m.__init__()
    m.lin = torch.nn.Linear(2, 3)
    assert {n for n, _ in R.walk("self", m)} == {"self.lin.weight", "self.lin.bias"}
