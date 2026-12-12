//! H1: `tfa go --flow native` with stub agents on a tiny synthetic project (CPU, no CUDA build).
//! The fake native binary computes a slot only when the agent's stub output marked it FILLED, so
//! progress really goes through `tfa verify` → `native/status.json`. The fake fta-prof counts its
//! runs and reports findings from `.tfa_test/findings_<n>.json`; step time depends on FAST/SLOW
//! markers in the sim slot.
use serde_json::{json, Value as J};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tfa::contract_types::DType;
use tfa::native_cli::{Env, GoNativeArgs};
use tfa::result_types as rt;
use tfa::verify::st::{self, Tensors, T};

static SERIAL: Mutex<()> = Mutex::new(());

const CONTRACT: &str = r#"
dims: {n_env: 8, obs: 4}
buffers:
  - {name: state,   shape: [n_env, obs], dtype: f32, owner_module: sim, readers: [obs], lifetime: persistent, truth: physics_step/in/state}
  - {name: obs_buf, shape: [1, n_env, obs], dtype: f32, owner_module: obs, lifetime: iteration}
kernels:
  - {name: observe,  module: obs, slot: observe, reads: [state], writes: [obs_buf], launch: {over: [n_env]}}
  - {name: sim_step, module: sim, slot: integrator, reads: [state], writes: [state], launch: {over: [n_env]}}
  - {name: init_state, module: sim, slot: reset, reads: [], writes: [state], launch: {over: [n_env]}}
setup: [init_state]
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
    inputs: {state: physics_step/in/state@0}
    expect: {state: physics_step/out/0@0}
modules:
  obs:      {dir: obs, owns_files: ["obs/**"], slots: [observe]}
  sim:      {dir: sim, owns_files: ["sim/**"], slots: [init_state, sim_step]}
  runner:   {dir: runner, owns_files: ["runner/**"]}
  verify:   {dir: verify, owns_files: ["verify/**"]}
"#;

const SPEC: &str = r#"
version: 1
entry: [python, train.py]
k: 1
seeds: [0]
env_per_step: 8
problem_size: {n_env: 8}
invariants:
  - {name: ep_return, kind: per_episode}
step_fns:
  - {name: observe, where: "train.py:1", clock: env_step, calls: 1, calls_recorded: 1, inputs: [{name: state, shape: [n_env, obs], dtype: f64}], outputs: [{name: '0', shape: [n_env, obs], dtype: f64}]}
  - {name: physics_step, where: "train.py:2", clock: env_step, calls: 1, calls_recorded: 1, inputs: [{name: state, shape: [n_env, obs], dtype: f64}], outputs: [{name: '0', shape: [n_env, obs], dtype: f64}]}
"#;

const FAKE_NATIVE: &str = r#"
import json, os, struct, sys
def rd(p):
    b = open(p, 'rb').read(); n = struct.unpack('<Q', b[:8])[0]; h = json.loads(b[8:8+n]); d = b[8+n:]; out = {}
    for k, v in h.items():
        if k == '__metadata__': continue
        s, e = v['data_offsets']; raw = d[s:e]
        if v['dtype'] == 'F64': out[k] = list(struct.unpack('<%dd' % (len(raw)//8), raw))
        elif v['dtype'] == 'F32': out[k] = list(struct.unpack('<%df' % (len(raw)//4), raw))
    return out
def wr(p, ts):
    h = {}; data = b''
    for k, v in ts.items():
        raw = struct.pack('<%df' % len(v), *v); h[k] = {'dtype': 'F32', 'shape': [8, 4] if len(v) == 32 else [len(v)], 'data_offsets': [len(data), len(data)+len(raw)]}; data += raw
    os.makedirs(os.path.dirname(p), exist_ok=True)
    hb = json.dumps(h).encode(); hb += b' ' * ((8 - len(hb) % 8) % 8)
    open(p, 'wb').write(struct.pack('<Q', len(hb)) + hb + data)
def filled(m, k):
    try: return 'FILLED' in open(os.path.join('native', m, 'kernels', k + '.cu'), encoding='utf8', errors='replace').read()
    except OSError: return False
vin = os.environ['FTA_VERIFY_IN']; vout = os.environ['FTA_VERIFY_OUT']; os.makedirs(vout, exist_ok=True)
cases = json.load(open(os.path.join(vin, 'cases.json')))['cases']; run = []
for c in cases:
    ins = {}
    for key, ref in c['inputs'].items():
        f, t = ref.split('#'); ins[key] = rd(os.path.join(vin, f))[t]
    x = ins.get('state', [0.0] * 32); out = {}
    # L2/L3 (test of the flow, not of the comparator): echo the recorded run of that seed
    if c['layer'] == 'L3':
        out['ep_return'] = rd(os.path.join('.tfa', 'baseline', 'truth', 'l3.safetensors'))['ep_return']
    elif c['layer'] == 'L2':
        tf = os.path.join('.tfa', 'baseline', 'truth', 'seed0.safetensors') if c['seed'] == 0 else os.path.join('.tfa', 'baseline', 'heldout', 'seed%d.safetensors' % c['seed'])
        tr = rd(tf)
        for o in c['outputs']: out[o] = tr[o]
    for o in ([] if c['layer'] != 'L1' else c['outputs']):
        if c['run'] == ['observe']: out[o] = x if filled('obs', 'observe') else [float('nan')] * 32
        else: out[o] = [2 * v for v in x] if filled('sim', 'sim_step') else [float('nan')] * 32
    wr(os.path.join(vout, c['name'] + '.safetensors'), out); run.append(c['name'])
json.dump({'cases_run': run, 'flags_off': [], 'replay': [], 'deterministic': True, 'device': 'cpu', 'errors': {}}, open(os.path.join(vout, 'DONE'), 'w'))
"#;

const FAKE_PROF: &str = r#"
import json, os, sys
a = sys.argv; out = a[a.index('--out') + 1]
os.makedirs('.tfa_test', exist_ok=True)
calls = os.path.join('.tfa_test', 'prof_calls'); n = (int(open(calls).read()) if os.path.exists(calls) else 0) + 1
open(calls, 'w').write(str(n))
src = open(os.path.join('native', 'sim', 'kernels', 'sim_step.cu'), encoding='utf8', errors='replace').read()
us = 100.0 if 'FAST' in src else 400.0 if 'SLOW' in src else 200.0
fp = os.path.join('.tfa_test', 'findings_%d.json' % n)
findings = json.load(open(fp)) if os.path.exists(fp) else []
os.makedirs(out, exist_ok=True)
json.dump({'steps': {'median_us': us, 'per_s': 1e6 / us, 'measured': 100}, 'measurement': {'confidence': 'ok', 'stop': 'steady'}, 'findings': findings, 'sol_table': [], 'gpu_other_processes': []}, open(os.path.join(out, 'summary.json'), 'w'))
print(json.dumps({'verdict': 'pass'}))
"#;

fn bf(x: f64) -> f64 {
    tfa::numerics::bf16_to_f32(tfa::numerics::f32_to_bf16(x as f32)) as f64
}

fn truth(low: bool, seed: u64) -> Tensors {
    let mut r = tfa::util::Rng(5 + seed * 101);
    let x: Vec<f64> = (0..32).map(|_| r.f64() - 0.5).collect();
    let q = |v: f64| if low { bf(v) } else { v };
    let mut m = Tensors::new();
    let t = |v: &[f64]| T::from_f64(DType::F64, vec![8, 4], v);
    m.insert("observe/in/state@0".into(), t(&x));
    m.insert("observe/out/0@0".into(), t(&x.iter().map(|v| q(*v)).collect::<Vec<_>>()));
    m.insert("physics_step/in/state@0".into(), t(&x));
    m.insert("physics_step/out/0@0".into(), t(&x.iter().map(|v| q(2.0 * v)).collect::<Vec<_>>()));
    m
}

struct P {
    dir: PathBuf,
    stub: PathBuf,
}

fn w(p: &Path, s: &str) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, s).unwrap();
}

fn project(name: &str) -> P {
    let base = std::env::temp_dir().join(format!("tfa_h1_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let dir = base.join("proj");
    let stub = base.join("stub");
    let b = dir.join(".tfa/baseline");
    w(&dir.join("train.py"), "# reference\n");
    w(&b.join("spec.yaml"), SPEC);
    st::write(&b.join("truth/seed0.safetensors"), &truth(false, 0)).unwrap();
    st::write(&b.join("truth_lowp/seed0.safetensors"), &truth(true, 0)).unwrap();
    for s in [1u64, 2] {
        st::write(&b.join(format!("heldout/seed{s}.safetensors")), &truth(false, s)).unwrap();
    }
    let mut r = tfa::util::Rng(99);
    let ret: Vec<f64> = (0..300).map(|_| 100.0 + 30.0 * (r.f64() - 0.5)).collect();
    let mut l3 = Tensors::new();
    l3.insert("ep_return".into(), T::from_f64(DType::F64, vec![300], &ret));
    st::write(&b.join("truth/l3.safetensors"), &l3).unwrap();
    w(&b.join("truth/DONE"), "");
    rt::save(&b.join("horizon.json"), &rt::Horizon { seed: 0, perturb_ulp: 1, h: 5, per_name: Default::default() }).unwrap();
    rt::save(&b.join("speed.json"), &rt::Speed { steps_per_s: 1000.0, env_steps_per_s: 8000.0, step_median_us: 1000.0, env_per_step: 8, confidence: "ok".into(), ..Default::default() }).unwrap();
    // stub agents
    w(&stub.join("planner/plan/native/contract.yaml"), CONTRACT);
    w(&stub.join("planner/replan/native/contract.yaml"), CONTRACT);
    w(&stub.join("worker/obs/obs/kernels/observe.cu"), "// FILLED observe\n");
    w(&stub.join("worker/sim/sim/kernels/sim_step.cu"), "// FILLED sim_step\n");
    let tools = base.join("tools");
    w(&tools.join("fake_native.py"), FAKE_NATIVE);
    w(&tools.join("fake_prof.py"), FAKE_PROF);
    std::env::set_var("FTA_FLOW_RUN", format!("python \"{}\"", tools.join("fake_native.py").display()));
    std::env::set_var("FTA_PROF", tools.join("fake_prof.py"));
    std::env::set_var("FTA_FLOW_BUILD", "");
    std::env::remove_var("FTA_FLOW_LAYERS");
    std::env::remove_var("FTA_GPU_LOCK");
    P { dir, stub }
}

impl P {
    fn findings(&self, n: usize, f: J) {
        w(&self.dir.join(format!(".tfa_test/findings_{n}.json")), &f.to_string());
    }
    fn go(&self, max_repairs: usize) -> (tfa::unit::Outcome, J) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let env = Env { project: self.dir.clone(), root: Some(root), json: false };
        let a = GoNativeArgs { entry: None, cpu: true, agents: format!("stub:{}", self.stub.display()), max_parallel: 4, max_repairs, speed_repairs: max_repairs };
        let o = tfa::agent_native::run(&env, &a).unwrap();
        let flow: J = serde_json::from_str(&std::fs::read_to_string(self.dir.join(".tfa/flow.json")).unwrap()).unwrap();
        (o, flow)
    }
    fn prof_calls(&self) -> usize {
        std::fs::read_to_string(self.dir.join(".tfa_test/prof_calls")).map(|s| s.trim().parse().unwrap()).unwrap_or(0)
    }
}

fn agents(flow: &J, role: &str) -> Vec<String> {
    flow["agents"].as_array().unwrap().iter().filter(|a| a["role"] == role).map(|a| a["key"].as_str().unwrap().to_string()).collect()
}

fn status_all_pass(p: &P) -> bool {
    tfa::status_types::Status::load(&p.dir.join("native/status.json")).unwrap().all_pass()
}

fn slot_finding(kernel: &str, rule: &str) -> J {
    json!({"id": rule, "severity": 0.3, "where": kernel, "evidence": format!("{rule} in {kernel}")})
}

#[test]
fn flow_measures_exactly_twice_without_repair() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = project("twice");
    let (o, flow) = p.go(3);
    assert_eq!(o.verdict, "pass", "{}\n{}", o.text, flow);
    assert_eq!(p.prof_calls(), 1, "the end measurement runs fta-prof once");
    let kinds: Vec<&str> = flow["measurements"].as_array().unwrap().iter().map(|m| m["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["baseline", "final"]);
    assert!(p.dir.join(".tfa/REPORT.md").exists());
    assert!(status_all_pass(&p));
}

#[test]
fn workers_launched_only_for_modules_with_slots() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = project("slots");
    let (_, flow) = p.go(0);
    let mut ws = agents(&flow, "worker");
    ws.sort();
    assert_eq!(ws, ["obs", "sim"], "runner and verify own no slot");
    assert!(p.dir.join(".tfa/wt/obs").exists() && !p.dir.join(".tfa/wt/runner").exists());
}

#[test]
fn flow_progress_from_status_json_only() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = project("status");
    // the sim worker's first attempt claims nothing useful (empty r0); only status.json shows it
    std::fs::create_dir_all(p.stub.join("worker/sim/r0")).unwrap();
    w(&p.stub.join("repair/sim/sim/kernels/sim_step.cu"), "// FILLED by repair\n");
    let (o, flow) = p.go(3);
    assert_eq!(o.verdict, "pass", "{}", o.text);
    assert_eq!(agents(&flow, "repair"), ["sim"], "only the module failing in status.json is repaired");
    assert!(status_all_pass(&p));
    assert_eq!(p.prof_calls(), 1, "no measurement of a failing build");
}

#[test]
fn flow_routes_spec_questions_to_planner() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = project("questions");
    w(&p.stub.join("worker/obs/r0/ASK"), "is obs f32 or f64?");
    w(&p.stub.join("worker/obs/r0/obs/kernels/observe.cu"), "// not yet\n");
    w(&p.stub.join("planner/answer/ANSWER"), "obs is f32 (spec.yaml obs.dtype)");
    let (o, flow) = p.go(1);
    assert_eq!(o.verdict, "pass", "{}", o.text);
    assert_eq!(flow["questions_routed"], json!(["q1"]));
    let seq: Vec<(String, String)> = flow["agents"].as_array().unwrap().iter().map(|a| (a["role"].as_str().unwrap().into(), a["key"].as_str().unwrap().into())).collect();
    let ans = seq.iter().position(|x| x == &("planner".into(), "answer".into())).expect("planner answered");
    assert!(seq[ans + 1..].contains(&("worker".into(), "obs".into())), "asking worker re-dispatched after the answer: {seq:?}");
    let q = std::fs::read_to_string(p.dir.join(".tfa/baseline/questions.jsonl")).unwrap();
    assert!(q.contains("\"answer_to\":\"q1\""));
}

#[test]
fn flow_routes_audit_items_to_owner_module() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = project("audit");
    p.findings(1, json!([slot_finding("sim_step", "register-spill"), slot_finding("observe", "small-kernel-launch-bound")]));
    let (_, flow) = p.go(1);
    assert_eq!(agents(&flow, "repair"), ["sim"], "slot finding -> owner module's repair agent");
    assert!(agents(&flow, "planner").contains(&"replan".to_string()), "structural finding -> planner re-plan");
    let au: J = serde_json::from_str(&std::fs::read_to_string(p.dir.join(".tfa/final/rounds/r0/audit.json")).unwrap()).unwrap();
    assert_eq!(au["items"]["sim"][0]["level"], "slot");
    assert_eq!(au["items"]["obs"][0]["level"], "structural");
}

#[test]
fn flow_repairs_then_remeasures() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = project("remeasure");
    p.findings(1, json!([slot_finding("sim_step", "register-spill")]));
    w(&p.stub.join("repair/sim/sim/kernels/sim_step.cu"), "// FILLED FAST\n");
    let (o, flow) = p.go(3);
    assert_eq!(o.verdict, "pass", "{}", o.text);
    assert_eq!(p.prof_calls(), 2, "repair -> one more end measurement");
    let s: rt::Speed = rt::load(&p.dir.join(".tfa/final/speed.json")).unwrap();
    assert!((s.step_median_us - 100.0).abs() < 1e-6, "end speed is the repaired build's: {}", s.step_median_us);
    assert_eq!(flow["best"]["round"], 1);
}

#[test]
fn flow_keeps_fastest_passing_build() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = project("fastest");
    p.findings(1, json!([slot_finding("sim_step", "register-spill")]));
    p.findings(2, json!([slot_finding("sim_step", "register-spill")]));
    w(&p.stub.join("repair/sim/sim/kernels/sim_step.cu"), "// FILLED SLOW\n");
    let (o, flow) = p.go(1);
    assert_eq!(o.verdict, "pass", "{}", o.text);
    assert_eq!(p.prof_calls(), 2);
    assert_eq!(flow["best"]["round"], 0);
    let src = std::fs::read_to_string(p.dir.join("native/sim/kernels/sim_step.cu")).unwrap();
    assert!(!src.contains("SLOW"), "slower repair rolled back");
    let s: rt::Speed = rt::load(&p.dir.join(".tfa/final/speed.json")).unwrap();
    assert!((s.step_median_us - 200.0).abs() < 1e-6);
    assert!(status_all_pass(&p));
}
