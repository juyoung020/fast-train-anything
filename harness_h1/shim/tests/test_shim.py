"""Task C1 done-definition: python -m pytest harness/shim/tests -q  (records the cartpole_ppo fixture once, ~40 s)."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import yaml

SHIM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(SHIM, "..", "tests", "fixtures", "cartpole_ppo")
sys.path.insert(0, SHIM)
import tfa_record as R  # noqa: E402

K = 4


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("baseline"))
    steps = os.path.join(out, "steps.txt")
    # no --stop-after-k: the reference keeps running after truth/DONE (measure phase), 8 iterations in all
    subprocess.run([sys.executable, os.path.join(SHIM, "tfa_record.py"), "--out", out, "--k", str(K), "--steps-file", steps,
                    "--", sys.executable, "reference.py", "--seed", "0", "--iters", "8", "--quiet"], cwd=FIX, check=True)
    r = subprocess.run([sys.executable, os.path.join(SHIM, "tfa_replay.py"), "--base", out, "--all"], cwd=FIX,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    summary = json.loads(r.stdout.strip().splitlines()[-1])
    return out, summary


def spec(out):
    return yaml.safe_load(open(os.path.join(out, "spec.yaml"), encoding="utf-8"))


def fixture_spec():
    return yaml.safe_load(open(os.path.join(FIX, "spec.yaml"), encoding="utf-8"))


def test_spec_has_cartpole_state_and_problem_size(base):
    s = spec(base[0])
    names = {t["name"] for t in s["state"]}
    assert {"state", "t", "params", "adam_m", "adam_v", "opt_step", "ep_ret"} <= names
    assert s["problem_size"] == {"n_env": 8, "t_len": 128, "hidden": 64, "n_mb": 4, "epochs": 4}
    assert s["algo_guess"] == "ppo" and s["k"] == K and s["seeds"] == [0] and s["env_per_step"] == 1024
    f = fixture_spec()
    assert {x["name"] for x in s["step_fns"]} == {x["name"] for x in f["step_fns"]}
    assert {x["name"] for x in s["rng_sites"]} == {x["name"] for x in f["rng_sites"]}
    clocks = {x["name"]: x["clock"] for x in s["step_fns"]}
    assert {x["name"]: x["clock"] for x in f["step_fns"]} == clocks
    assert s["hyperparameters"]["clip_coef"] == 0.2 and s["constants"]["GRAVITY"] == 9.8


def test_boundary_tensors_recorded_per_step_fn(base):
    s = spec(base[0])
    t = R.StFile(os.path.join(base[0], "truth", "seed0.safetensors"))
    for fn in s["step_fns"]:
        assert fn["calls_recorded"] > 0, fn["name"]
        for io, key in (("in", "inputs"), ("out", "outputs")):
            for x in fn[key]:
                for c in (0, fn["calls_recorded"] - 1):
                    assert f"{fn['name']}/{io}/{x['name']}@{c}" in t, (fn["name"], io, x["name"], c)
    # the fixture contract's L1 case names resolve
    for n in ["reset_done/in/state@10", "policy_forward/in/obs@128", "adamw_update/in/step@0", "clip_grad_norm/in/grad@0",
              "gae/out/1@0", "mlp_forward_train/out/5@0", "terminal/out/0@0"]:
        assert n in t, n
    assert t.get("adamw_update/in/step@0").shape == ()
    rng = R.StFile(os.path.join(base[0], "rng", "seed0.safetensors"))
    assert rng.get("init_params.uniform@0").size == 9155
    assert rng.get("sample_action.random@0").size == 8


def test_truth_done_before_measure_steps(base):
    out = base[0]
    assert os.path.exists(os.path.join(out, "truth", "DONE"))
    lines = open(os.path.join(out, "steps.txt")).read().split("\n")
    tags = [l.split()[1] for l in lines if l.strip()]
    assert tags == ["record"] * K + ["measure"] * (8 - K), tags


def test_replay_with_recorded_rng_is_identical(base):
    rep = json.load(open(os.path.join(base[0], "truth", "replay.json")))
    assert rep["identical"] and rep["compared"] > 1000, rep


def test_lowp_differs_but_close(base):
    out = base[0]
    hi = R.StFile(os.path.join(out, "truth", "seed0.safetensors"))
    lo = R.StFile(os.path.join(out, "truth_lowp", "seed0.safetensors"))
    for n in ["physics_step/out/0@3", "mlp_forward_train/out/0@2", "gae/out/0@1", "adamw_update/out/0@5"]:
        a, b = hi.get(n), lo.get(n)
        assert a.dtype == b.dtype and a.shape == b.shape, n
        assert not np.array_equal(a, b), f"{n}: low precision identical"
        assert np.max(np.abs(a - b)) <= 2e-2 * max(np.max(np.abs(a)), 1e-6), n
    # exact (integer) outputs stay exact
    assert np.array_equal(hi.get("terminal/out/1@3"), lo.get("terminal/out/1@3"))
    assert not base[1]["lowp"]["skipped"], base[1]["lowp"]["skipped"]
    assert spec(out)["fp32_ok"] is True


def test_heldout_uses_other_seed(base):
    out = base[0]
    hi = R.StFile(os.path.join(out, "truth", "seed0.safetensors"))
    for s in (1, 2):
        h = R.StFile(os.path.join(out, "heldout", f"seed{s}.safetensors"))
        assert h.meta["seed"] == str(s)
        assert set(h.names()) >= {n for n in hi.names() if n.startswith("physics_step/")}
        assert not np.array_equal(hi.get("policy_forward/in/params@0"), h.get("policy_forward/in/params@0"))
        assert R.StFile(os.path.join(out, "rng", f"seed{s}.safetensors")).meta["seed"] == str(s)
    hz = json.load(open(os.path.join(out, "horizon.json")))
    assert hz["perturb_ulp"] == 1 and 0 < hz["h"] and "physics_step/out/0" in hz["per_name"]


def test_insensitive_case_flagged(base):
    rep = json.load(open(os.path.join(base[0], "truth", "insensitive.json")))
    assert "terminal" in rep["insensitive"], rep["by_fn"]  # bool outputs do not move under small input noise
    assert "physics_step" not in rep["insensitive"] and "mlp_forward_train" not in rep["insensitive"]
    assert all("@" in c for c in rep["cases"])


def test_l3_truth_from_episodes(base):
    l3 = R.StFile(os.path.join(base[0], "truth", "l3.safetensors"))
    r, n = l3.get("ep_return"), l3.get("ep_len")
    assert r.size > 0 and np.array_equal(r, n)  # CartPole: return = length
    assert {i["name"] for i in spec(base[0])["invariants"]} == {"ep_return", "ep_len"}
