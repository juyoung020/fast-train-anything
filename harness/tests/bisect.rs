//! F2: `tfa bisect`. The fake native binary is a separate process (Python, stdlib only) that honours
//! the binary contract: `--fta-verify`, `FTA_VERIFY_IN`, `FTA_OFF`, `FTA_REPLAY_MODULES`, sentinel
//! prefill, `verify_out/<case>.safetensors` + `DONE`.
use std::path::PathBuf;
use tfa::contract_types::DType;
use tfa::native_cli::{BisectArgs, Env};
use tfa::result_types::{self as rt, BisectReport};
use tfa::verify::st::{self, Tensors, T};

const CONTRACT: &str = r#"
dims: {n_env: 8, obs: 4}
buffers:
  - {name: state,   shape: [n_env, obs], dtype: f32, owner_module: sim, readers: [obs], lifetime: persistent}
  - {name: obs_buf, shape: [n_env, obs], dtype: f32, owner_module: obs, lifetime: iteration}
kernels:
  - {name: observe,  module: obs, slot: observe, reads: [state], writes: [obs_buf], launch: {over: [n_env]}}
  - {name: sim_step, module: sim, slot: integrator, reads: [state], writes: [state], launch: {over: [n_env]}}
order: [observe, sim_step]
flags:
  - {name: graph_capture, module: runner, technique_ids: [cuda-graph-capture], class: perf}
  - {name: fused_mlp,     module: obs,    technique_ids: [kernel-fusion], class: perf}
  - {name: bf16_mlp,      module: obs,    technique_ids: [bf16-matmul], class: numerics}
  - {name: soa_state,     module: sim,    technique_ids: [soa-layout], class: perf}
  - {name: det_reduce,    module: sim,    technique_ids: [deterministic-reduction], class: numerics}
  - {name: async_log,     module: runner, technique_ids: [pinned-host-staging], class: perf}
l1_cases:
  - {name: observe_t0,  module: obs, run: [observe],  inputs: {state: observe/in/state@0},     expect: {obs_buf: observe/out/0@0}}
  - {name: sim_step_t0, module: sim, run: [sim_step], inputs: {state: physics_step/in/state@0}, expect: {state: physics_step/out/0@0}}
modules:
  obs:    {dir: obs, owns_files: ["obs/**"], slots: [observe]}
  sim:    {dir: sim, owns_files: ["sim/**"], slots: [sim_step]}
  runner: {dir: runner, owns_files: ["runner/**"]}
"#;

/// observe: copy; sim_step: 2x+1. Bugs (templated per test): flag `BAD_FLAG` on (not in FTA_OFF)
/// corrupts env 3; module `BAD_MODULE` computes wrongly unless it is replayed.
const FAKE: &str = r##"
import json, os, struct, sys
assert "--fta-verify" in sys.argv
vin = os.environ["FTA_VERIFY_IN"]; vout = os.environ.get("FTA_VERIFY_OUT", "verify_out")
off = set(filter(None, os.environ.get("FTA_OFF", "").split(",")))
rep = set(filter(None, os.environ.get("FTA_REPLAY_MODULES", "").split(",")))
bad_flag = "BAD_FLAG"; bad_mod = "BAD_MODULE"
def rd(p):
    b = open(p, "rb").read(); n = struct.unpack("<Q", b[:8])[0]; h = json.loads(b[8:8+n]); body = b[8+n:]; out = {}
    for k, v in h.items():
        if k == "__metadata__": continue
        s, e = v["data_offsets"]; raw = body[s:e]
        fmt = {"F64": "d", "F32": "f", "I32": "i"}[v["dtype"]]
        out[k] = (v["shape"], list(struct.unpack("<%d%s" % (len(raw) // struct.calcsize(fmt), fmt), raw)))
    return out
def wr(p, ts):
    hdr = {}; body = b""
    for k, (shape, vals) in ts.items():
        raw = struct.pack("<%df" % len(vals), *vals); hdr[k] = {"dtype": "F32", "shape": shape, "data_offsets": [len(body), len(body) + len(raw)]}; body += raw
    h = json.dumps(hdr).encode(); h += b" " * ((8 - len(h) % 8) % 8)
    os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(struct.pack("<Q", len(h)) + h + body)
cases = json.load(open(os.path.join(vin, "cases.json")))
os.makedirs(vout, exist_ok=True); done = []
for c in cases["cases"]:
    ins = {}
    for k, ref in c["inputs"].items():
        f, t = ref.split("#"); ins[k] = rd(os.path.join(vin, f))[t]
    shape, x = ins["state"]
    out = {o: (shape, [float("nan")] * len(x)) for o in c["outputs"]}   # sentinel prefill
    if c["module"] in rep:
        out.update(rd(os.path.join(vin, "replay", c["name"] + ".safetensors")))
    else:
        y = list(x) if c["run"] == ["observe"] else [2 * v + 1 for v in x]
        if bad_flag and bad_flag not in off:
            for j in range(4): y[3 * 4 + j] += 0.25
        if c["module"] == bad_mod:
            y = [v * 1.01 for v in y]
        out[c["outputs"][0]] = (shape, y)
    wr(os.path.join(vout, c["name"] + ".safetensors"), out); done.append(c["name"])
json.dump({"cases_run": done, "flags_off": sorted(off), "replay": sorted(rep), "deterministic": True, "device": "cpu", "errors": {}}, open(os.path.join(vout, "DONE"), "w"))
"##;

fn python() -> Option<String> {
    for p in ["python", "python3"] {
        if std::process::Command::new(p).arg("--version").output().map(|o| o.status.success()).unwrap_or(false) {
            return Some(p.into());
        }
    }
    None
}

fn t(v: &[f64]) -> T {
    T::from_f64(DType::F64, vec![8, 4], v)
}

fn truth(seed: u64) -> Tensors {
    let mut r = tfa::util::Rng(seed + 3);
    let x: Vec<f64> = (0..32).map(|_| r.f64() - 0.5).collect();
    let y: Vec<f64> = x.iter().map(|v| 2.0 * v + 1.0).collect();
    let mut m = Tensors::new();
    m.insert("observe/in/state@0".into(), t(&x));
    m.insert("observe/out/0@0".into(), t(&x));
    m.insert("physics_step/in/state@0".into(), t(&x));
    m.insert("physics_step/out/0@0".into(), t(&y));
    m
}

fn project(name: &str) -> (PathBuf, Env, String) {
    project_with(name, "", "")
}

fn project_with(name: &str, bad_flag: &str, bad_module: &str) -> (PathBuf, Env, String) {
    let dir = std::env::temp_dir().join(format!("tfa_lane_f_bisect_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("native")).unwrap();
    std::fs::write(dir.join("native/contract.yaml"), CONTRACT).unwrap();
    st::write(&dir.join(".tfa/baseline/truth/seed0.safetensors"), &truth(0)).unwrap();
    for s in [5u64, 6] {
        st::write(&dir.join(format!(".tfa/baseline/heldout/seed{s}.safetensors")), &truth(s)).unwrap();
    }
    std::fs::write(dir.join("fake_native.py"), FAKE.replace("BAD_FLAG", bad_flag).replace("BAD_MODULE", bad_module)).unwrap();
    std::fs::write(dir.join("fake_bad.py"), FAKE.replace("BAD_FLAG", "det_reduce").replace("BAD_MODULE", "")).unwrap();
    let run = format!("{} \"{}\"", python().unwrap(), dir.join("fake_native.py").display());
    (dir.clone(), Env { project: dir, root: None, json: false }, run)
}

fn bargs(run: &str, flags: Option<&str>, modules: Option<&str>) -> BisectArgs {
    use clap::Parser;
    #[derive(Parser)]
    struct W {
        #[command(flatten)]
        a: BisectArgs,
    }
    let mut v = vec!["x".to_string(), "--run".into(), run.into(), "--layers".into(), "L1".into()];
    if let Some(f) = flags {
        v.extend(["--flags".into(), f.into()]);
    }
    if let Some(m) = modules {
        v.extend(["--modules".into(), m.into()]);
    }
    W::parse_from(v).a
}

#[test]
fn ddmin_finds_minimal_sets() {
    let all: Vec<String> = (0..9).map(|i| format!("f{i}")).collect();
    let mut n = 0;
    let got = tfa::bisect::ddmin(&all, &mut |a: &[String]| {
        n += 1;
        Ok(a.contains(&"f6".to_string()))
    })
    .unwrap();
    assert_eq!(got, vec!["f6".to_string()]);
    assert!(n <= 12, "binary search, not exhaustive: {n} trials");
    // a pair that only fails together
    let got = tfa::bisect::ddmin(&all, &mut |a: &[String]| Ok(a.contains(&"f1".to_string()) && a.contains(&"f7".to_string()))).unwrap();
    assert_eq!(got, vec!["f1".to_string(), "f7".to_string()]);
}

#[test]
fn bisect_finds_single_bad_flag() {
    if python().is_none() {
        eprintln!("skipped: no python for the fake native binary");
        return;
    }
    let (dir, env, run) = project_with("flag", "soa_state", "");
    let o = tfa::bisect::run(&env, &bargs(&run, Some("all"), None)).unwrap();
    let rep: BisectReport = rt::load(&dir.join(".tfa/bisect.json")).unwrap();
    assert_eq!(rep.verdict, "found", "{}", o.text);
    assert_eq!(rep.culprits, vec!["soa_state".to_string()], "{}", o.text);
    assert_eq!(rep.fastest_passing_flags_off, Some(vec!["soa_state".to_string()]));
    assert!(rep.tried.len() <= 10, "{} trials", rep.tried.len());
    assert!(o.text.contains("FTA_OFF=soa_state") && o.text.lines().count() <= 10, "{}", o.text);
    // bisect trials never write status.json
    assert!(!dir.join("native/status.json").exists());
}

#[test]
fn bisect_isolates_bad_module_by_replay() {
    if python().is_none() {
        eprintln!("skipped: no python for the fake native binary");
        return;
    }
    let (dir, env, run) = project_with("module", "", "sim");
    let o = tfa::bisect::run(&env, &bargs(&run, None, Some("all"))).unwrap();
    let rep: BisectReport = rt::load(&dir.join(".tfa/bisect.json")).unwrap();
    assert_eq!((rep.verdict.as_str(), rep.by.as_str()), ("found", "modules"), "{}", o.text);
    assert_eq!(rep.culprits, vec!["sim".to_string()], "{}", o.text);
    // everything replayed passes; sim native fails
    assert!(rep.tried.iter().any(|t| t.replay.len() == 2 && t.verdict == "pass"));
    assert!(!dir.join("native/status.json").exists());
}

#[test]
fn verify_run_flag_runs_the_binary_as_a_process() {
    if python().is_none() {
        return;
    }
    let (dir, env, run) = project("verify_run");
    use clap::Parser;
    #[derive(Parser)]
    struct W {
        #[command(flatten)]
        a: tfa::native_cli::VerifyArgs,
    }
    let a = W::parse_from(["x", "--layers", "L1", "--run", run.as_str()]).a;
    let o = tfa::verify::run(&env, &a).unwrap();
    assert_eq!(o.verdict, "pass", "{}", o.text);
    assert!(tfa::status_types::Status::load(&dir.join("native/status.json")).unwrap().all_pass());
    // the same binary with a bad flag on fails, and the status follows
    let bad = run.replace("fake_native.py", "fake_bad.py");
    let a = W::parse_from(["x", "--layers", "L1", "--run", bad.as_str()]).a;
    let o = tfa::verify::run(&env, &a).unwrap();
    assert_eq!(o.verdict, "fail", "{}", o.text);
    assert!(o.text.contains("only env 3 differs"), "{}", o.text);
    assert!(!tfa::status_types::Status::load(&dir.join("native/status.json")).unwrap().all_pass());
}
