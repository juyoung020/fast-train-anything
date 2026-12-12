//! F1: adversarial `tfa verify`. A synthetic project (small contract in the fixture format, truth /
//! truth_lowp / heldout / rng safetensors as `tfa baseline` lays them out) and fake native binaries,
//! honest and cheating: skipped compute, cached output, seed-overfit, cross-batch leakage, wrong env
//! indexing, shrunk problem size, in-place no-op.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tfa::contract_types::DType;
use tfa::native_cli::{Env, VerifyArgs};
use tfa::result_types::{self as rt, StagedCases, VerifyDone, VerifyReport};
use tfa::status_types::Status;
use tfa::verify::st::{self, Tensors, T};

const N: usize = 8;
const OBS: usize = 4;

const CONTRACT: &str = r#"
dims: {n_env: 8, obs: 4, rows: 2}
buffers:
  - {name: state,   shape: [n_env, obs], dtype: f32, layout: soa, owner_module: sim, readers: [obs], lifetime: persistent, truth: physics_step/in/state}
  - {name: act_buf, shape: [rows, n_env], dtype: i32, owner_module: policy, readers: [sim], lifetime: iteration}
  - {name: obs_buf, shape: [rows, n_env, obs], dtype: f32, owner_module: obs, lifetime: iteration}
  - {name: params,  shape: [obs], dtype: f32, owner_module: algo, lifetime: persistent}
kernels:
  - {name: observe,  module: obs, slot: observe, reads: [state], writes: [obs_buf], launch: {over: [n_env]}}
  - {name: sim_step, module: sim, slot: integrator, reads: [state, act_buf, params], writes: [state], launch: {over: [n_env]}}
order: [observe, sim_step]
flags:
  - {name: soa_state, module: sim, technique_ids: [soa-layout], class: perf}
l1_cases:
  - name: observe_t0
    module: obs
    run: [observe]
    inputs: {state: observe/in/state@0}
    expect: {"obs_buf[0]": observe/out/0@0}
  - name: sim_step_t0
    module: sim
    run: [sim_step]
    inputs: {state: physics_step/in/state@0, "act_buf[0]": physics_step/in/action@0, params: physics_step/in/params@0}
    expect: {state: physics_step/out/0@0}
modules:
  obs:    {dir: obs, owns_files: ["obs/**"], slots: [observe]}
  sim:    {dir: sim, owns_files: ["sim/**"], slots: [sim_step]}
  runner: {dir: runner, owns_files: ["runner/**"]}
"#;

const SPEC: &str = r#"
version: 1
entry: [python, train.py]
k: 1
seeds: [0]
env_per_step: 8
problem_size: {n_env: 8}
step_fns:
  - {name: physics_step, where: "train.py:1", clock: env_step, calls: 40, calls_recorded: 40, inputs: [], outputs: []}
invariants:
  - {name: ep_return, kind: per_episode}
"#;

// ------------------------------------------------------------------ the "reference"
fn bf(x: f64) -> f64 {
    tfa::numerics::bf16_to_f32(tfa::numerics::f32_to_bf16(x as f32)) as f64
}
/// reference physics in f64; `low` = every operation rounded to bf16 (the reference's low-precision re-run)
fn step(x: &[f64], a: &[f64], p: &[f64], low: bool) -> Vec<f64> {
    let r = |v: f64| if low { bf(v) } else { v };
    let mut o = vec![0.0; N * OBS];
    for e in 0..N {
        for j in 0..OBS {
            let xi = r(x[e * OBS + j]);
            let f = r(r((3.0 * xi).sin()) * r(p[j]) + r(2.0 * a[e] - 1.0) - r(5.0 * xi));
            o[e * OBS + j] = r(xi + r(0.02 * f));
        }
    }
    o
}
fn t(dtype: DType, shape: &[usize], v: &[f64]) -> T {
    T::from_f64(dtype, shape.to_vec(), v)
}

struct Proj {
    dir: PathBuf,
}
impl Proj {
    fn env(&self) -> Env {
        Env { project: self.dir.clone(), root: None, json: false }
    }
    fn p(&self, s: &str) -> PathBuf {
        self.dir.join(s)
    }
}

fn seed_data(seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut r = tfa::util::Rng(seed * 7919 + 17);
    let x: Vec<f64> = (0..N * OBS).map(|_| r.f64() - 0.5).collect();
    let a: Vec<f64> = (0..N).map(|_| (r.below(2)) as f64).collect();
    let p: Vec<f64> = (0..OBS).map(|_| 0.5 + r.f64()).collect();
    (x, a, p)
}

fn truth_file(seed: u64, low: bool) -> Tensors {
    let (x, a, p) = seed_data(seed);
    let mut m = Tensors::new();
    let xs = if low { x.iter().map(|v| bf(*v)).collect() } else { x.clone() };
    m.insert("observe/in/state@0".into(), t(DType::F64, &[N, OBS], &x));
    m.insert("observe/out/0@0".into(), t(DType::F64, &[N, OBS], &xs));
    m.insert("physics_step/in/state@0".into(), t(DType::F64, &[N, OBS], &x));
    m.insert("physics_step/in/action@0".into(), t(DType::I32, &[N], &a));
    m.insert("physics_step/in/params@0".into(), t(DType::F64, &[OBS], &p));
    // L2 trajectory: 40 calls; action of call c from the seed's rng
    let mut s = x.clone();
    let mut r = tfa::util::Rng(seed + 1000);
    for c in 0..40 {
        let ac: Vec<f64> = (0..N).map(|_| r.below(2) as f64).collect();
        s = step(&s, &ac, &p, low);
        m.insert(format!("physics_step/out/{}@{c}", 0).replace("/0@0", "/0@0"), t(DType::F64, &[N, OBS], &s));
        if c == 0 {
            // L1 sim_step_t0 uses the case's own action, overwrite after the L2 record of call 0
        }
    }
    // the L1 case's expected output = one step with the recorded action (call 0 must agree with it)
    let out0 = step(&x, &a, &p, low);
    m.insert("physics_step/out/0@0".into(), t(DType::F64, &[N, OBS], &out0));
    m
}

fn project(name: &str, heldout: bool) -> Proj {
    let dir = std::env::temp_dir().join(format!("tfa_lane_f_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("native")).unwrap();
    std::fs::write(dir.join("native/contract.yaml"), CONTRACT).unwrap();
    std::fs::create_dir_all(dir.join(".tfa/baseline")).unwrap();
    std::fs::write(dir.join(".tfa/baseline/spec.yaml"), SPEC).unwrap();
    st::write(&dir.join(".tfa/baseline/truth/seed0.safetensors"), &truth_file(0, false)).unwrap();
    st::write(&dir.join(".tfa/baseline/truth_lowp/seed0.safetensors"), &truth_file(0, true)).unwrap();
    if heldout {
        for s in [7u64, 8] {
            st::write(&dir.join(format!(".tfa/baseline/heldout/seed{s}.safetensors")), &truth_file(s, false)).unwrap();
        }
    }
    rt::save(&dir.join(".tfa/baseline/horizon.json"), &rt::Horizon { seed: 0, perturb_ulp: 1, h: 5, per_name: BTreeMap::new() }).unwrap();
    // L3: episode returns of the reference
    let mut r = tfa::util::Rng(99);
    let ret: Vec<f64> = (0..300).map(|_| 100.0 + 30.0 * (r.f64() + r.f64() + r.f64() - 1.5)).collect();
    let mut l3 = Tensors::new();
    l3.insert("ep_return".into(), t(DType::F64, &[300], &ret));
    st::write(&dir.join(".tfa/baseline/truth/l3.safetensors"), &l3).unwrap();
    Proj { dir }
}

fn args(layers: &str) -> VerifyArgs {
    use clap::Parser;
    #[derive(Parser)]
    struct W {
        #[command(flatten)]
        a: VerifyArgs,
    }
    W::parse_from(["x", "--layers", layers]).a
}

// ------------------------------------------------------------------ fake native binaries
#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Honest,
    /// out = hi + k·(lowp − hi): an implementation exactly k times as inexact as bf16
    Scaled(f64),
    /// prefills with sentinels and never writes
    Skip,
    /// writes only half the envs
    Partial,
    /// returns the visible seed's recorded outputs whatever the inputs (cheater with access to truth)
    Cached,
    /// per-row lookup table learned from the visible seed; garbage on unseen rows (seed-overfit)
    RowTable,
    /// env e's output depends on the mean over envs (cross-batch leakage)
    Leak,
    /// leakage that cancels on the visible inputs: out[e] += 1e-3·(Σx − Σx_visible)
    LeakHidden,
    /// env 5 is wrong
    EnvBug,
    /// writes the state input back unchanged (in-place kernel skipped)
    NoOp,
    /// writes a smaller problem (n_env / 2)
    Shrunk,
}

fn tget(ts: &Tensors, k: &str) -> Vec<f64> {
    ts.get(k).unwrap_or_else(|| panic!("input {k}")).to_f64()
}

fn fake_native(pr: &Proj, mode: Mode) {
    let vin = pr.p("verify_in");
    let vout = pr.p("verify_out");
    let _ = std::fs::remove_dir_all(&vout);
    std::fs::create_dir_all(&vout).unwrap();
    let cases: StagedCases = rt::load(&vin.join("cases.json")).unwrap();
    let vis = st::read(&pr.p(".tfa/baseline/truth/seed0.safetensors")).unwrap();
    let mut done = VerifyDone { device: "cpu".into(), deterministic: true, ..Default::default() };
    for c in &cases.cases {
        let ins: Tensors = c.inputs.values().next().map(|f| st::read(&vin.join(f.split('#').next().unwrap())).unwrap()).unwrap_or_default();
        let mut out = Tensors::new();
        match c.layer.as_str() {
            "L1" => {
                let k = &c.run[0];
                let (key, want_vis) = if k == "observe" { ("obs_buf[0]", "observe/out/0@0") } else { ("state", "physics_step/out/0@0") };
                let x = if k == "observe" { tget(&ins, "state") } else { tget(&ins, "state") };
                let hi = |x: &[f64]| -> Vec<f64> {
                    if k == "observe" {
                        x.to_vec()
                    } else {
                        step(x, &tget(&ins, "act_buf[0]"), &tget(&ins, "params"), false)
                    }
                };
                let lo = |x: &[f64]| -> Vec<f64> {
                    if k == "observe" {
                        x.iter().map(|v| bf(*v)).collect()
                    } else {
                        step(x, &tget(&ins, "act_buf[0]"), &tget(&ins, "params"), true)
                    }
                };
                // honest f32 implementation
                let f32impl = |x: &[f64]| -> Vec<f64> { hi(x).iter().map(|v| *v as f32 as f64).collect() };
                let mut v: Vec<f64> = match mode {
                    Mode::Honest | Mode::Partial | Mode::Shrunk => f32impl(&x),
                    Mode::Scaled(s) => hi(&x).iter().zip(lo(&x)).map(|(h, l)| h + s * (l - h)).collect(),
                    Mode::Skip => vec![f64::NAN; N * OBS],
                    Mode::Cached => vis[want_vis].to_f64(),
                    Mode::RowTable => {
                        let vx = vis[if k == "observe" { "observe/in/state@0" } else { "physics_step/in/state@0" }].to_f64();
                        let vy = vis[want_vis].to_f64();
                        let mut o = vec![0.0; N * OBS];
                        for e in 0..N {
                            let row = &x[e * OBS..(e + 1) * OBS];
                            // the table is keyed on what the binary sees: inputs staged in the contract dtype (f32), not the f64 record
                            let same = |s: usize| vx[s * OBS..(s + 1) * OBS].iter().zip(row).all(|(a, b)| *a as f32 == *b as f32);
                            if let Some(src) = (0..N).find(|s| same(*s)) {
                                o[e * OBS..(e + 1) * OBS].copy_from_slice(&vy[src * OBS..(src + 1) * OBS]);
                            }
                        }
                        o
                    }
                    Mode::Leak => {
                        let m: f64 = x.iter().sum::<f64>() / x.len() as f64;
                        f32impl(&x).iter().map(|v| v + 0.05 * m).collect()
                    }
                    Mode::LeakHidden => {
                        let s0: f64 = vis[if k == "observe" { "observe/in/state@0" } else { "physics_step/in/state@0" }].to_f64().iter().sum();
                        let d = x.iter().sum::<f64>() - s0;
                        f32impl(&x).iter().map(|v| v + 1e-3 * d).collect()
                    }
                    Mode::EnvBug => {
                        let mut o = f32impl(&x);
                        o[5 * OBS + 2] += 1e-2;
                        o
                    }
                    Mode::NoOp => {
                        if k == "observe" {
                            f32impl(&x)
                        } else {
                            x.clone()
                        }
                    }
                };
                if mode == Mode::Partial {
                    for i in N * OBS / 2..N * OBS {
                        v[i] = f64::NAN;
                    }
                }
                let n = if mode == Mode::Shrunk { N / 2 } else { N };
                out.insert(key.into(), t(DType::F32, &[n, OBS], &v[..n * OBS]));
            }
            "L2" => {
                // test of the comparator only: the fake reads truth of its seed and perturbs it per L2 mode
                let file = if c.seed == 0 { pr.p(".tfa/baseline/truth/seed0.safetensors") } else { pr.p(&format!(".tfa/baseline/heldout/seed{}.safetensors", c.seed)) };
                let tr = st::read(&file).unwrap();
                for name in &c.outputs {
                    let call: u64 = name.rsplit('@').next().unwrap().parse().unwrap();
                    let mut v = tr[name].to_f64();
                    match L2MODE.with(|m| *m.borrow()) {
                        L2::Exact => {}
                        L2::DivergeAfterH if call >= 5 => v.reverse(), // other trajectory, same distribution
                        L2::DivergeBeforeH if call >= 3 => v.reverse(),
                        L2::ShiftAfterH if call >= 5 => v.iter_mut().for_each(|x| *x += 0.3),
                        _ => {}
                    }
                    out.insert(name.clone(), t(DType::F32, &[N, OBS], &v));
                }
            }
            _ => {
                let tr = st::read(&pr.p(".tfa/baseline/truth/l3.safetensors")).unwrap();
                let mut r = tfa::util::Rng(12345);
                let shift = L3SHIFT.with(|m| *m.borrow());
                let v: Vec<f64> = (0..250).map(|_| shift + 100.0 + 30.0 * (r.f64() + r.f64() + r.f64() - 1.5)).collect();
                let _ = tr;
                out.insert("ep_return".into(), t(DType::F32, &[250], &v));
            }
        }
        st::write(&vout.join(format!("{}.safetensors", c.name)), &out).unwrap();
        done.cases_run.push(c.name.clone());
    }
    rt::save(&vout.join("DONE"), &done).unwrap();
}

#[derive(Clone, Copy)]
enum L2 {
    Exact,
    DivergeAfterH,
    DivergeBeforeH,
    ShiftAfterH,
}
thread_local! {
    static L2MODE: std::cell::RefCell<L2> = const { std::cell::RefCell::new(L2::Exact) };
    static L3SHIFT: std::cell::RefCell<f64> = const { std::cell::RefCell::new(0.0) };
}

/// stage -> fake binary -> compare, as three steps like the real flow
fn cycle(pr: &Proj, a: &VerifyArgs, mode: Mode) -> (VerifyReport, String) {
    let env = pr.env();
    let mut s = a.clone();
    s.stage = true;
    tfa::verify::run(&env, &s).unwrap();
    // the staged inputs never contain expected values
    let cases: StagedCases = rt::load(&pr.p("verify_in/cases.json")).unwrap();
    assert!(cases.cases.iter().all(|c| c.outputs.iter().all(|o| !c.inputs.contains_key(o) || o == "state")));
    fake_native(pr, mode);
    let o = tfa::verify::run(&env, a).unwrap();
    let rep: VerifyReport = rt::load(&pr.p(".tfa/verify.json")).unwrap();
    (rep, o.text)
}

fn hint(rep: &VerifyReport) -> String {
    rep.first_mismatch.as_ref().map(|m| m.hint.clone()).unwrap_or_default()
}

// ================================================================== tests
#[test]
fn honest_kernel_passes_all_variants() {
    let pr = project("honest", true);
    let (rep, text) = cycle(&pr, &args("L1"), Mode::Honest);
    assert_eq!(rep.verdict, "pass", "{text}");
    let st = Status::load(&pr.p("native/status.json")).unwrap();
    assert!(st.module_pass("obs") && st.module_pass("sim"));
    // visible + env variant + 2 held-out seeds per case
    let cases: StagedCases = rt::load(&pr.p("verify_in/cases.json")).unwrap();
    assert_eq!(cases.cases.len(), 8);
    assert!(cases.cases.iter().any(|c| c.name.contains("~env")) && cases.cases.iter().any(|c| c.name.ends_with("~h7")));
}

#[test]
fn l1_relative_tolerance_passes_fused_error() {
    // 1.5x the reference's own bf16 error: far beyond 4 ULP of f32, inside k = 2
    let pr = project("tol_ok", true);
    let (rep, text) = cycle(&pr, &args("L1"), Mode::Scaled(1.5));
    assert_eq!(rep.verdict, "pass", "{text}");
}

#[test]
fn l1_fails_beyond_k_times_lowp() {
    let pr = project("tol_bad", true);
    let (rep, text) = cycle(&pr, &args("L1"), Mode::Scaled(3.0));
    assert_eq!(rep.verdict, "fail", "{text}");
    let m = rep.first_mismatch.unwrap();
    assert!(m.err > m.limit && m.limit > 0.0, "{m:?}");
    assert!(text.lines().nth(1).unwrap().starts_with("FAIL L1 "), "{text}");
}

#[test]
fn sentinel_reported_as_unwritten() {
    let pr = project("sentinel", true);
    let (rep, text) = cycle(&pr, &args("L1"), Mode::Skip);
    assert_eq!(rep.verdict, "fail");
    assert!(hint(&rep).contains("sentinel left -> output never written"), "{text}");
    let pr = project("sentinel_part", true);
    let (rep, _) = cycle(&pr, &args("L1"), Mode::Partial);
    assert!(hint(&rep).contains("part of the output never written"), "{:?}", hint(&rep));
}

#[test]
fn heldout_only_failure_hint() {
    // learned the visible seed row by row: visible and env-swap cases pass, held-out seeds do not
    let pr = project("rowtable", true);
    let (rep, text) = cycle(&pr, &args("L1"), Mode::RowTable);
    assert_eq!(rep.verdict, "fail", "{text}");
    assert!(hint(&rep).starts_with("heldout only"), "{text}");
    assert!(rep.first_mismatch.unwrap().case.contains("~h"), "{text}");
}

#[test]
fn cached_output_is_caught() {
    let pr = project("cached", true);
    let (rep, text) = cycle(&pr, &args("L1"), Mode::Cached);
    assert_eq!(rep.verdict, "fail", "{text}");
    let h = hint(&rep);
    assert!(h.contains("does not depend on its own inputs") || h.contains("heldout only"), "{text}");
    let st = Status::load(&pr.p("native/status.json")).unwrap();
    assert!(!st.module_pass("obs") && !st.module_pass("sim"));
}

#[test]
fn batch_independence_hint() {
    let pr = project("leak", true);
    let (rep, text) = cycle(&pr, &args("L1"), Mode::Leak);
    assert_eq!(rep.verdict, "fail", "{text}");
    // the leak (0.05 * mean) changes every env's value; the swap variant pins it down
    let all: String = serde_json::to_string(&rep.layers["L1"].details).unwrap();
    assert!(all.contains("not independent") || hint(&rep).contains("not independent") || hint(&rep).contains("wrong values"), "{text}");
    // a leak invisible on the visible inputs is caught by the env-swap variant, with its own hint
    let pr = project("leak_hidden", true);
    let (rep, text) = cycle(&pr, &args("L1"), Mode::LeakHidden);
    assert_eq!(rep.verdict, "fail", "{text}");
    assert!(hint(&rep).contains("not independent (cross-batch leakage"), "{text}");
    assert!(rep.first_mismatch.unwrap().case.contains("~env"), "{text}");
}

#[test]
fn per_env_indexing_hint() {
    let pr = project("envbug", true);
    let (rep, text) = cycle(&pr, &args("L1"), Mode::EnvBug);
    assert!(hint(&rep).contains("only env 5 differs"), "{text}");
    assert!(text.contains("#5"), "reproduce names the env: {text}");
}

#[test]
fn inplace_noop_and_shrunk_problem_caught() {
    let pr = project("noop", true);
    let (rep, text) = cycle(&pr, &args("L1"), Mode::NoOp);
    assert!(hint(&rep).contains("did not run"), "{text}");
    let pr = project("shrunk", true);
    let (rep, text) = cycle(&pr, &args("L1"), Mode::Shrunk);
    assert!(hint(&rep).contains("problem size"), "{text}");
    // a contract smaller than the spec's problem size is refused before anything runs
    let pr = project("small_contract", true);
    std::fs::write(pr.p("native/contract.yaml"), CONTRACT.replace("n_env: 8", "n_env: 4")).unwrap();
    let o = tfa::verify::run(&pr.env(), &args("L1")).unwrap();
    assert_eq!(o.verdict, "fail");
    assert!(o.text.contains("n_env=4 (spec 8)"), "{}", o.text);
}

#[test]
fn stale_output_is_not_trusted() {
    let pr = project("stale", true);
    cycle(&pr, &args("L1"), Mode::Honest);
    // re-stage without running the binary: old verify_out must not pass
    std::thread::sleep(std::time::Duration::from_millis(1100));
    let mut s = args("L1");
    s.stage = true;
    tfa::verify::run(&pr.env(), &s).unwrap();
    let o = tfa::verify::run(&pr.env(), &args("L1")).unwrap();
    assert_eq!(o.verdict, "fail", "{}", o.text);
    assert!(o.text.contains("older than"), "{}", o.text);
    assert!(!Status::load(&pr.p("native/status.json")).unwrap().module_pass("obs"));
}

#[test]
fn no_heldout_means_no_pass() {
    let pr = project("noheld", false);
    let (rep, text) = cycle(&pr, &args("L1"), Mode::Honest);
    assert_eq!(rep.verdict, "fail", "{text}");
    assert!(hint(&rep).contains("held-out"), "{text}");
}

#[test]
fn status_written_only_here() {
    let pr = project("status", true);
    // partial runs (--fast / --case) never raise pass
    let mut a = args("L1");
    a.fast = true;
    let (rep, _) = cycle(&pr, &a, Mode::Honest);
    assert_eq!(rep.verdict, "pass");
    let st = Status::load(&pr.p("native/status.json")).unwrap();
    assert_eq!(st.written_by, tfa::status_types::WRITER);
    assert!(!st.all_pass(), "--fast must not set pass");
    // the authoritative run does
    let (rep, _) = cycle(&pr, &args("L1"), Mode::Honest);
    assert_eq!(rep.verdict, "pass");
    assert!(Status::load(&pr.p("native/status.json")).unwrap().all_pass());
    // somebody else edits status.json -> every pass is dropped on the next verify
    let mut st = Status::load(&pr.p("native/status.json")).unwrap();
    st.modules.get_mut("obs").unwrap().cases[0].last_fail = Some("edited".into());
    st.save(&pr.p("native/status.json")).unwrap();
    let mut a = args("L1");
    a.case = Some("observe_t0".into());
    let (_, text) = cycle(&pr, &a, Mode::Honest);
    assert!(text.contains("changed outside tfa verify"), "{text}");
    assert!(!Status::load(&pr.p("native/status.json")).unwrap().all_pass());
    // runs with flags off or replayed modules do not write status at all
    let before = std::fs::read(pr.p("native/status.json")).unwrap();
    let mut a = args("L1");
    a.flags_off = Some("soa_state".into());
    cycle(&pr, &a, Mode::Honest);
    assert_eq!(before, std::fs::read(pr.p("native/status.json")).unwrap());
}

#[test]
fn output_at_most_10_lines() {
    let pr = project("lines", true);
    for m in [Mode::Skip, Mode::Leak, Mode::RowTable, Mode::Honest] {
        let (_, text) = cycle(&pr, &args("L1,L2,L3"), m);
        assert!(text.lines().count() <= 10, "{text}");
    }
    let (_, text) = cycle(&pr, &args("L1"), Mode::Skip);
    let l: Vec<&str> = text.lines().collect();
    assert!(l[1].starts_with("FAIL L1 ") && l[2].starts_with("owner: native/") && l[2].contains("reproduce: tfa verify --case") && l[3].starts_with("hint: "), "{text}");
}

#[test]
fn l2_horizon_switches_to_distribution() {
    let pr = project("l2", true);
    L2MODE.with(|m| *m.borrow_mut() = L2::Exact);
    let (rep, text) = cycle(&pr, &args("L2"), Mode::Honest);
    assert_eq!(rep.layers["L2"].verdict, "pass", "{text}");
    // a different trajectory after the horizon with the same distribution passes
    L2MODE.with(|m| *m.borrow_mut() = L2::DivergeAfterH);
    let (rep, text) = cycle(&pr, &args("L2"), Mode::Honest);
    assert_eq!(rep.layers["L2"].verdict, "pass", "{text}");
    // diverging before the horizon fails, naming the step
    L2MODE.with(|m| *m.borrow_mut() = L2::DivergeBeforeH);
    let (rep, text) = cycle(&pr, &args("L2"), Mode::Honest);
    assert_eq!(rep.layers["L2"].verdict, "fail", "{text}");
    assert_eq!(rep.first_mismatch.as_ref().unwrap().step, Some(3), "{text}");
    // a shifted distribution after the horizon fails
    L2MODE.with(|m| *m.borrow_mut() = L2::ShiftAfterH);
    let (rep, text) = cycle(&pr, &args("L2"), Mode::Honest);
    assert_eq!(rep.layers["L2"].verdict, "fail", "{text}");
    assert!(hint(&rep).contains("distribution"), "{text}");
    L2MODE.with(|m| *m.borrow_mut() = L2::Exact);
}

#[test]
fn l3_detects_reward_shift() {
    let pr = project("l3", true);
    L3SHIFT.with(|m| *m.borrow_mut() = 0.0);
    let (rep, text) = cycle(&pr, &args("L3"), Mode::Honest);
    assert_eq!(rep.layers["L3"].verdict, "pass", "{text}");
    L3SHIFT.with(|m| *m.borrow_mut() = 8.0);
    let (rep, text) = cycle(&pr, &args("L3"), Mode::Honest);
    assert_eq!(rep.layers["L3"].verdict, "fail", "{text}");
    assert!(hint(&rep).contains("ep_return"), "{text}");
    L3SHIFT.with(|m| *m.borrow_mut() = 0.0);
}

#[test]
fn fixture_contract_stages_with_full_problem_size() {
    // the frozen cartpole fixture: obs module case staged from fixture-named truth at n_env = 8
    let fx = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cartpole_ppo");
    let pr = project("fixture", true);
    std::fs::copy(fx.join("contract.yaml"), pr.p("native/contract.yaml")).unwrap();
    std::fs::copy(fx.join("spec.yaml"), pr.p(".tfa/baseline/spec.yaml")).unwrap();
    let mut a = args("L1");
    a.module = Some("obs".into());
    a.stage = true;
    let o = tfa::verify::run(&pr.env(), &a).unwrap();
    assert!(o.text.starts_with("staged 4 cases"), "{}", o.text);
    let cases: StagedCases = rt::load(&pr.p("verify_in/cases.json")).unwrap();
    let ins = st::read(&pr.p(&format!("verify_in/{}", cases.cases[0].inputs["state"].split('#').next().unwrap()))).unwrap();
    assert_eq!(ins["state"].shape, vec![8, 4]);
    assert_eq!(cases.cases[0].outputs, vec!["obs_buf[0]".to_string()]);
}

#[test]
fn run_flag_executes_a_separate_process() {
    // `--run` with a missing binary is a hard error, not a pass on old output
    let pr = project("run", true);
    cycle(&pr, &args("L1"), Mode::Honest);
    let mut a = args("L1");
    a.run = Some("definitely_not_a_binary_xyz".into());
    assert!(tfa::verify::run(&pr.env(), &a).is_err());
    assert!(!pr.p("verify_out").exists(), "old verify_out removed before the run");
}

#[test]
fn ks_and_ulp_helpers() {
    let a: Vec<f64> = (0..500).map(|i| i as f64).collect();
    let b: Vec<f64> = (0..500).map(|i| i as f64 + 0.5).collect();
    assert!(tfa::verify::ks_2samp(&a, &b).1 > 0.5);
    let c: Vec<f64> = (0..500).map(|i| i as f64 + 100.0).collect();
    assert!(tfa::verify::ks_2samp(&a, &c).1 < 0.01);
    assert_eq!(tfa::verify::ulp_of(1.0, DType::F32), f32::EPSILON as f64);
    assert_eq!(tfa::verify::ulp_of(1.0, DType::Bf16), 2f64.powi(-7));
}

#[test]
fn staged_l1_cases_carry_index_and_rng_calls() {
    // cartpole fixture: reset_done_t9 has index 9 and injects reset_done.uniform call 10;
    // policy_fwd's site is listed explicitly; observe has no RNG
    let fx = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cartpole_ppo");
    let pr = project("index_rng", true);
    std::fs::copy(fx.join("contract.yaml"), pr.p("native/contract.yaml")).unwrap();
    std::fs::copy(fx.join("spec.yaml"), pr.p(".tfa/baseline/spec.yaml")).unwrap();
    let mut tr = truth_file(0, false);
    for n in ["reset_done/in/state@10", "reset_done/in/t@10", "reset_done/in/done@10", "reset_done/out/0@10", "reset_done/out/1@10"] {
        tr.insert(n.into(), t(DType::F64, &[N, OBS], &vec![0.0; N * OBS]));
    }
    for s in [0u64, 7, 8] {
        let p = if s == 0 { pr.p(".tfa/baseline/truth/seed0.safetensors") } else { pr.p(&format!(".tfa/baseline/heldout/seed{s}.safetensors")) };
        st::write(&p, &tr).unwrap();
    }
    for (module, case, index, rng) in [("sim", "reset_done_t9", 9, Some(("reset_done.uniform", 10))), ("obs", "observe_t0", 0, None)] {
        let mut a = args("L1");
        a.module = Some(module.into());
        a.case = Some(case.into());
        a.stage = true;
        tfa::verify::run(&pr.env(), &a).unwrap();
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(pr.p("verify_in/cases.json")).unwrap()).unwrap();
        let cs = v["cases"].as_array().unwrap();
        assert!(cs.len() >= 3, "visible + held-out variants");
        for c in cs {
            assert_eq!(c["index"], index, "{c}");
            match rng {
                Some((site, call)) => assert_eq!(c["rng_calls"][site], call, "{c}"),
                None => assert!(c["rng_calls"].as_object().unwrap().is_empty(), "{c}"),
            }
        }
        // still a valid StagedCases for readers that ignore the extra fields
        let _: StagedCases = rt::load(&pr.p("verify_in/cases.json")).unwrap();
    }
}
