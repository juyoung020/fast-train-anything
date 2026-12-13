use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tfa::native_cli::{BaselineArgs, Env, SolArgs, SpecAskArgs};
use tfa::result_types::{load, Speed};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}
fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cartpole_ppo")
}
fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("tfa-c2-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}
fn env(project: &Path) -> Env {
    Env { project: project.to_path_buf(), root: Some(repo()), json: false }
}

const STUB: &str = r#"
import json, os, subprocess, sys, time
a = sys.argv[1:]
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "calls.txt"), "a").write(" ".join(a) + "\n")
out = a[a.index("--out") + 1]
cmd = a[a.index("--") + 1:]
assert "--hold-until" in a and "--steps-file" in a
os.makedirs(out, exist_ok=True)
t0 = time.time()
subprocess.run(cmd, check=True)
json.dump({"verdict": "info", "measurement": {"stop": "target exited", "confidence": "ok", "hold_s": 1.5},
           "steps": {"per_s": 20.0, "measured": 3, "median_us": 50000.0}, "gpu_other_processes": []},
          open(os.path.join(out, "summary.json"), "w"))
print(json.dumps({"verdict": "info", "dir": out}))
"#;

struct Run {
    project: PathBuf,
    verdict: String,
    text: String,
    stub_dir: PathBuf,
}

fn baseline_run() -> &'static Run {
    static R: OnceLock<Run> = OnceLock::new();
    R.get_or_init(|| {
        let project = tmp("baseline");
        std::fs::copy(fixture().join("reference.py"), project.join("reference.py")).unwrap();
        let stub_dir = tmp("stub");
        std::fs::write(stub_dir.join("fta_prof_stub.py"), STUB).unwrap();
        let a = BaselineArgs {
            entry: "python reference.py --seed 0 --iters 6 --quiet".into(),
            k: 3,
            budget: 60.0,
            hold_budget: 120.0,
            env_per_step: None,
            out: ".tfa/baseline".into(),
            python: None,
            fta_prof: Some(stub_dir.join("fta_prof_stub.py")),
            heldout_seeds: 1,
            lowp: None,
            external_oracle: None,
        };
        let o = tfa::baseline::run(&env(&project), &a).unwrap();
        Run { project, verdict: o.verdict, text: o.text, stub_dir }
    })
}

#[test]
fn baseline_spawns_reference_once() {
    let r = baseline_run();
    assert_eq!(r.verdict, "pass", "{}", r.text);
    let calls = std::fs::read_to_string(r.stub_dir.join("calls.txt")).unwrap();
    assert_eq!(calls.lines().count(), 1, "fta-prof must run exactly once: {calls}");
    let line = calls.lines().next().unwrap();
    assert!(line.contains("tfa_record.py") && line.contains("reference.py"), "{line}");
    let steps = std::fs::read_to_string(r.project.join(".tfa/baseline/steps.txt")).unwrap();
    let tags: Vec<&str> = steps.lines().map(|l| l.split_whitespace().nth(1).unwrap()).collect();
    assert_eq!(tags, ["record", "record", "record", "measure", "measure", "measure"]);
}

#[test]
fn baseline_outputs_complete() {
    let r = baseline_run();
    assert_eq!(r.verdict, "pass", "{}", r.text);
    let b = r.project.join(".tfa/baseline");
    for p in ["spec.yaml", "truth/seed0.safetensors", "truth/DONE", "truth_lowp/seed0.safetensors", "heldout/seed1.safetensors",
        "rng/seed0.safetensors", "rng/seed1.safetensors", "speed.json", "horizon.json", "prof/summary.json", "truth/insensitive.json", "truth/replay.json"] {
        assert!(b.join(p).exists(), "missing {p}");
    }
    let s: Speed = load(&b.join("speed.json")).unwrap();
    assert_eq!(s.env_per_step, 1024);
    assert!((s.env_steps_per_s - 20.0 * 1024.0).abs() < 1e-6 && s.confidence == "ok" && s.hold_s == 1.5);
    let spec = tfa::spec_types::Spec::load(&b.join("spec.yaml")).unwrap();
    assert_eq!(spec.k, 3);
    assert!(spec.step_fn("physics_step").is_some() && spec.rng_site("reset_done.uniform").is_some());
    assert!(r.text.lines().count() <= 10, "{}", r.text);
}

fn sol_args(project: &Path) -> SolArgs {
    SolArgs {
        spec: fixture().join("spec.yaml"),
        contract: Some(fixture().join("contract.yaml")),
        gpu: "RTX 5070 Ti".into(),
        speed: project.join("speed.json"),
        out: ".tfa/sol.json".into(),
    }
}

#[test]
fn sol_cartpole_bytes_bound() {
    let project = tmp("sol");
    tfa::result_types::save(&project.join("speed.json"), &Speed { env_steps_per_s: 20_000.0, ..Default::default() }).unwrap();
    let o = tfa::sol::run(&env(&project), &sol_args(&project)).unwrap();
    assert!(o.text.lines().count() <= 10, "{}", o.text);
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(project.join(".tfa/sol.json")).unwrap()).unwrap();
    let k = v["kernels"].as_array().unwrap();
    assert_eq!(k.len(), 13);
    let sim = k.iter().find(|x| x["kernel"] == "sim_step").unwrap();
    let per_launch = (128 + 32 + 4096 + 128 + 32 + 4096 + 4096 + 32) as f64;
    assert_eq!(sim["bytes"].as_f64().unwrap(), per_launch * 128.0);
    assert_eq!(sim["bound"], "latency");
    let adamw = k.iter().find(|x| x["kernel"] == "adamw").unwrap();
    assert!(adamw["bytes"].as_f64().unwrap() > 16.0 * 9155.0 * 4.0 * 6.0);
    let design = v["design_min_step_s"].as_f64().unwrap();
    let sum: f64 = k.iter().map(|x| x["min_time_us"].as_f64().unwrap()).sum();
    assert!((design - sum * 1e-6).abs() < 1e-12 && design > 0.0);
    assert_eq!(v["design"]["launches_per_step"].as_f64().unwrap(), 128.0 * 4.0 + 4.0 + 16.0 * 5.0 + 1.0);
    let ideal = &v["ideal"];
    let state = 2.0 * (8.0 * 4.0 * 4.0 + 8.0 * 8.0 + 3.0 * 9155.0 * 4.0 + 8.0);
    assert_eq!(ideal["bytes_detail"]["persistent_state_rw"].as_f64().unwrap(), state);
    assert_eq!(ideal["bytes_detail"]["experience_written"].as_f64().unwrap(), 1024.0 * (4.0 * 8.0 + 1.0));
    let min = v["min_step_s"].as_f64().unwrap();
    assert!(min > 0.0 && min < design, "ideal {min} must be below design {design}");
    assert!((v["max_env_steps_per_s"].as_f64().unwrap() / (1024.0 / min) - 1.0).abs() < 1e-12);
    assert_eq!(v["baseline_env_steps_per_s"].as_f64(), Some(20_000.0));
    assert!(v["max_speedup_x"].as_f64().unwrap() > v["design_speedup_x"].as_f64().unwrap());
    assert_eq!(v["device"]["peak_bw_gbs"].as_f64(), Some(896.0));
}

#[test]
fn spec_ask_appends_question() {
    let project = tmp("ask");
    let a = |q: &str| SpecAskArgs { question: q.into(), module: Some("sim".into()), wait: 0.0, spec: ".tfa/baseline/spec.yaml".into(), questions: ".tfa/baseline/questions.jsonl".into() };
    let o1 = tfa::spec_ask::run(&env(&project), &a("which integrator does physics_step use?")).unwrap();
    let o2 = tfa::spec_ask::run(&env(&project), &a("is theta in radians?")).unwrap();
    assert_eq!(o1.data["id"], "q1");
    assert_eq!(o2.data["id"], "q2");
    assert_eq!(o2.text.lines().count(), 1, "{}", o2.text);
    let rows = tfa::util::read_jsonl(&project.join(".tfa/baseline/questions.jsonl")).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[1]["module"], "sim");
    assert_eq!(rows[1]["status"], "open");
    tfa::util::append_jsonl(&project.join(".tfa/baseline/questions.jsonl"), &serde_json::json!({"answer_to": "q3", "spec_keys": ["constants.TAU"], "text": "explicit Euler, tau 0.02"})).unwrap();
    let mut w = a("time step?");
    w.wait = 2.0;
    let o3 = tfa::spec_ask::run(&env(&project), &w).unwrap();
    assert_eq!(o3.verdict, "pass", "{}", o3.text);
    assert!(o3.text.contains("Euler"));
}

#[test]
#[ignore = "gpu"]
fn baseline_real_fta_prof() {
    let project = tmp("real");
    std::fs::copy(fixture().join("reference.py"), project.join("reference.py")).unwrap();
    let a = BaselineArgs { entry: "python reference.py --seed 0 --iters 400 --quiet".into(), k: 8, budget: 20.0, hold_budget: 120.0, env_per_step: None,
        out: ".tfa/baseline".into(), python: None, fta_prof: None, heldout_seeds: 1, lowp: None, external_oracle: None };
    let o = tfa::baseline::run(&env(&project), &a).unwrap();
    println!("{}", o.text);
    assert_eq!(o.verdict, "pass", "{}", o.data);
    let s: Speed = load(&project.join(".tfa/baseline/speed.json")).unwrap();
    assert!(s.steps_per_s > 0.0 && s.env_steps_per_s > 0.0, "{s:?}");
}

#[test]
fn sol_latency_cached_and_overridable() {
    let cache = tmp("latcache");
    let f = tfa::sol::latency_file(&cache, "NVIDIA GeForce RTX 5070 Ti");
    assert!(f.ends_with("latency/NVIDIA_GeForce_RTX_5070_Ti.json"));
    std::fs::create_dir_all(f.parent().unwrap()).unwrap();
    std::fs::write(&f, r#"{"graph_node_us": 0.5, "grid_sync_us": 0.45, "block_stage_us": 0.03, "fma_f32_ns": 1.4, "fma_f64_ns": 17.0, "ex2_ns": 6.1, "shfl_ns": 9.9, "lds_ns": 9.5, "source": "measured"}"#).unwrap();
    let v = tfa::sol::latency_with(&cache, "NVIDIA GeForce RTX 5070 Ti", false).unwrap();
    assert_eq!(v["source"], "cached");
    let mut ce = tfa::sol::Ceil::default();
    let mut notes = vec![];
    tfa::sol::apply_latency(&mut ce, Some(v), &mut notes);
    assert_eq!((ce.launch_us, ce.stage_us, ce.latency_source.as_str()), (0.5, 0.45, "cached"));
    let mut ce2 = tfa::sol::Ceil::default();
    tfa::sol::apply_latency(&mut ce2, None, &mut notes);
    assert_eq!((ce2.launch_us, ce2.stage_us, ce2.latency_source.as_str()), (tfa::sol::LAUNCH_US, tfa::sol::STAGE_US, "assumed"));
    assert!(notes.iter().any(|n| n.contains("not measured")));
}

#[test]
#[ignore = "gpu"]
fn sol_latency_measured_on_gpu() {
    let cache = tmp("latgpu");
    let v = tfa::sol::latency_with(&cache, "probe-gpu", true).unwrap();
    println!("{v}");
    let node = v["graph_node_us"].as_f64().unwrap();
    let grid = v["grid_sync_us"].as_f64().unwrap();
    let blk = v["block_stage_us"].as_f64().unwrap();
    let eager = v["eager_launch_us"].as_f64().unwrap();
    assert!(node > 0.05 && node < 20.0, "graph node {node} us");
    assert!(grid > 0.01 && grid < 50.0, "grid sync {grid} us");
    assert!(blk > 0.0 && blk < grid, "block stage {blk} < grid sync {grid}");
    assert!(eager > node, "eager launch {eager} slower than a graph node {node}");
    assert!(tfa::sol::latency_file(&cache, "probe-gpu").exists());
    assert_eq!(tfa::sol::latency_with(&cache, "probe-gpu", false).unwrap()["source"], "cached");
}

#[test]
fn sol_design_never_below_ideal() {
    use tfa::contract_types::{Contract, Dim};
    let spec0 = tfa::spec_types::Spec::load(&fixture().join("spec.yaml")).unwrap();
    let c0 = Contract::load(&fixture().join("contract.yaml")).unwrap();
    let cart = tfa::sol::Ceil { dram_gbs: 749.5, fp32_tflops: 46.06, bf16_tflops: 92.2, launch_us: 0.639, stage_us: 0.447, block_stage_us: 0.0306, ..Default::default() };
    let mut notes = vec![];
    let ideal = tfa::sol::ideal(&spec0, &cart, &mut notes)["min_step_s"].as_f64().unwrap();
    let (_, sum, _) = tfa::sol::design(&c0, &cart).unwrap();
    assert!(sum >= ideal, "fixture: kernel sum {sum} < ideal {ideal}");
    let mut r = tfa::util::Rng(7);
    let mut n = 0;
    for t_len in [1i64, 16, 128, 2048] {
        for (epochs, n_mb) in [(1i64, 1i64), (4, 4), (10, 32)] {
            for n_env in [1i64, 8, 4096] {
                let mut spec = spec0.clone();
                let mut c = c0.clone();
                for (k, v) in [("t_len", t_len), ("epochs", epochs), ("n_mb", n_mb), ("n_env", n_env)] {
                    spec.problem_size.insert(k.into(), v);
                    if c.dims.contains_key(k) {
                        c.dims.insert(k.into(), Dim::N(v));
                    }
                }
                spec.env_per_step = (t_len * n_env) as _;
                for _ in 0..4 {
                    let ce = tfa::sol::Ceil {
                        dram_gbs: 100.0 + 8000.0 * r.f64(),
                        fp32_tflops: 5.0 + 100.0 * r.f64(),
                        bf16_tflops: 10.0 + 1000.0 * r.f64(),
                        launch_us: 0.1 + 10.0 * r.f64(),
                        stage_us: 0.01 + 5.0 * r.f64(),
                        block_stage_us: 0.005 + 1.0 * r.f64(),
                        ..Default::default()
                    };
                    let id = tfa::sol::ideal(&spec, &ce, &mut notes)["min_step_s"].as_f64().unwrap();
                    let (_, sum, _) = tfa::sol::design(&c, &ce).unwrap();
                    let (d, _) = tfa::sol::design_floor(sum, id);
                    assert!(id > 0.0 && d >= id, "t_len {t_len} epochs {epochs} n_mb {n_mb} n_env {n_env} {ce:?}: design {d} < ideal {id}");
                    n += 1;
                }
            }
        }
    }
    assert_eq!(n, 4 * 3 * 3 * 4);
}

#[test]
fn ideal_counts_reduction_chains_at_measured_latency() {
    let spec = tfa::spec_types::Spec::load(&fixture().join("spec.yaml")).unwrap();
    let base = tfa::sol::Ceil { dram_gbs: 749.5, fp32_tflops: 46.06, bf16_tflops: 92.2, launch_us: 0.639, stage_us: 0.447, block_stage_us: 0.0306, ..Default::default() };
    let mut notes = vec![];
    let with = |fma: f64, shfl: f64, ex2: f64| {
        let mut ce = base.clone();
        ce.latency = serde_json::json!({"fma_f32_ns": fma, "shfl_ns": shfl, "ex2_ns": ex2});
        tfa::sol::ideal(&spec, &ce, &mut vec![])
    };
    let assumed = tfa::sol::ideal(&spec, &base, &mut notes);
    assert!(notes.iter().any(|n| n.contains("dependent-op latencies not measured")), "{notes:?}");
    let fast = with(1.0, 5.0, 5.0);
    let slow = with(2.0, 20.0, 10.0);
    let us = |v: &serde_json::Value| v["terms_us"]["stages"].as_f64().unwrap();
    let barrier_only = (base.launch_us + fast["stages"].as_f64().unwrap() * base.block_stage_us) * 1.0;
    assert!(us(&fast) > barrier_only, "chains add to the barriers: {} vs {barrier_only}", us(&fast));
    assert!(us(&slow) > us(&fast), "slower ops give a larger bound");
    assert_eq!(slow["op_latency_ns"]["shfl"].as_f64().unwrap(), 20.0);
    assert!(us(&assumed) > 0.0);
}
