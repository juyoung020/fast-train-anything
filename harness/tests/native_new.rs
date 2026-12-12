//! D2 done-definition: `tfa native new` generates a skeleton with the fast structure built in.
//!
//! One generated project is shared (built once); tests that build or edit it hold `LOCK`.
//! GPU tests (`empty_slot_fails_its_l1_with_sentinel`) need CUDA + a device; without them they
//! report and return.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use tfa::codegen::st;
use tfa::contract_types::{Contract, DType};
use tfa::status_types::Status;

static LOCK: Mutex<()> = Mutex::new(());
static PROJECT: OnceLock<PathBuf> = OnceLock::new();

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}
fn fixture(f: &str) -> PathBuf {
    root().join("harness/tests/fixtures/cartpole_ppo").join(f)
}
fn tfa(project: &Path, args: &[&str]) -> (i32, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_tfa")).args(["--root", root().to_str().unwrap(), "--project", project.to_str().unwrap()]).args(args).output().unwrap();
    (o.status.code().unwrap_or(-1), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))
}

/// Seed-0 truth for the observe_t0 case: obs = f32(state) with state [8,4] f64.
fn write_truth(project: &Path) {
    let mut ts = BTreeMap::new();
    let state: Vec<f64> = (0..32).map(|i| ((i * 37 % 11) as f64 - 5.0) * 0.0123 + i as f64 * 1e-3).collect();
    let obs: Vec<f64> = state.iter().map(|x| *x as f32 as f64).collect();
    ts.insert("observe/in/state@0".to_string(), st::T::from_f64(DType::F64, vec![8, 4], &state));
    ts.insert("observe/out/0@0".to_string(), st::T::from_f64(DType::F32, vec![8, 4], &obs));
    st::save(&project.join(".tfa/baseline/truth/seed0.safetensors"), &ts, &BTreeMap::new()).unwrap();
}

fn project() -> &'static PathBuf {
    PROJECT.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("tfa_d2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("native")).unwrap();
        std::fs::create_dir_all(dir.join(".tfa/baseline")).unwrap();
        // the reference lives in the project, next to native/ — worktrees must not see it
        std::fs::copy(fixture("reference.py"), dir.join("reference.py")).unwrap();
        std::fs::copy(fixture("contract.yaml"), dir.join("native/contract.yaml")).unwrap();
        std::fs::copy(fixture("spec.yaml"), dir.join(".tfa/baseline/spec.yaml")).unwrap();
        write_truth(&dir);
        let (code, out) = tfa(&dir, &["native", "new", "--worktrees"]);
        assert_eq!(code, 0, "{out}");
        assert!(out.lines().count() <= 10, "{out}");
        dir
    })
}

fn cargo(native: &Path, args: &[&str]) -> (bool, String) {
    let o = Command::new("cargo")
        .current_dir(native)
        .args(args)
        .env("CARGO_TARGET_DIR", native.join("target"))
        .env("FTA_CUDA_ARCHS", std::env::var("FTA_CUDA_ARCHS").unwrap_or_else(|_| "sm_120".into()))
        .output()
        .unwrap();
    (o.status.success(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))
}

fn files(dir: &Path, base: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        let n = e.file_name();
        if n == "target" || n == ".git" {
            continue;
        }
        if p.is_dir() {
            files(&p, base, out);
        } else {
            out.push(p.strip_prefix(base).unwrap().to_path_buf());
        }
    }
}

#[test]
fn slot_file_has_menu_and_parts() {
    let n = project().join("native");
    let s = std::fs::read_to_string(n.join("obs/kernels/observe.cu")).unwrap();
    assert!(s.contains("SLOT obs.observe - kind `observe`"), "{s}");
    assert!(s.contains("Menu - techniques placed on `observe` slots"), "{s}");
    // a technique the obs placement puts on observe slots
    let placed: Vec<String> = tfa::placement_types::load_placement(&root().join("ontology/cards/placement/obs.yaml"))
        .unwrap()
        .into_iter()
        .filter(|p| p.place.to_string() == "slot:observe")
        .map(|p| p.id)
        .collect();
    assert!(!placed.is_empty());
    // the menu is capped (native_new::MENU_CAP, ranked); the rest is pointed to `tfa onto search`
    let shown = placed.iter().filter(|id| s.contains(&format!("  - {id} - "))).count();
    assert!(shown >= placed.len().min(tfa::native_new::MENU_CAP / 2), "menu shows {shown} of {} obs observe placements", placed.len());
    let menu_lines = s.lines().skip_while(|l| !l.contains("Menu - techniques placed on")).skip(1).take_while(|l| l.contains("  - ")).count();
    assert!(menu_lines <= tfa::native_new::MENU_CAP + 1, "{menu_lines} menu lines");
    assert!(s.contains("Parts (fta-core") && s.contains("  tile - 128-bit coalesced"), "{s}");
    assert!(s.contains("Design lower bound") && s.contains("Brief: go below"), "{s}");
    assert!(s.contains("in     state") && s.contains("out    obs_buf"), "{s}");
    assert!(s.contains("__global__ void observe_kernel(\n    const float* __restrict__ state_in,\n    float* __restrict__ obs_buf_out,\n    long long idx"), "{s}");
    assert!(s.contains("// SLOT BODY: empty"), "{s}");
    // in-place buffers get one `_inout` pointer, rng sites one FtaRng each
    let r = std::fs::read_to_string(n.join("sim/kernels/reset_done.cu")).unwrap();
    assert!(r.contains("float* __restrict__ state_inout") && r.contains("FtaRng rng_reset_done_uniform"), "{r}");
    // the generated header has the SoA index helper
    let h = std::fs::read_to_string(n.join("gen/contract_gen.cuh")).unwrap();
    assert!(h.contains("static FTA_HD long long state_at(long long i0, long long i1) { return (i1) * FTA_STATE_D0 + i0; }"), "{h}");
}

#[test]
fn slot_header_uses_sol_bound_when_present() {
    let c = Contract::load(&fixture("contract.yaml")).unwrap();
    let (m, _) = tfa::native_new::menus(&root()).unwrap();
    let sol = tfa::result_types::SolReport {
        device: tfa::result_types::Device { name: "RTX 5070 Ti".into(), ..Default::default() },
        kernels: vec![tfa::result_types::KernelBound { kernel: "observe".into(), module: "obs".into(), flops: 0.0, bytes: 256.0, min_time_us: 0.37, bound: "memory".into() }],
        ..Default::default()
    };
    let ctx = tfa::codegen::Ctx { menus: &m, sol: Some(&sol), env_dim: "n_env" };
    let (placed, _) = tfa::codegen::layout(&c, "n_env").unwrap();
    let s = tfa::codegen::slot_file(&c, c.kernel("observe").unwrap(), &placed, &ctx).unwrap();
    assert!(s.contains("Design lower bound (tfa sol, RTX 5070 Ti): 0.37 us per training step (all launches), memory-bound"), "{s}");
}

#[test]
fn status_starts_all_false() {
    let s = Status::load(&project().join("native/status.json")).unwrap();
    let c = Contract::load(&fixture("contract.yaml")).unwrap();
    let n: usize = s.modules.values().map(|m| m.cases.len()).sum();
    assert_eq!(n, c.l1_cases.len() + 2);
    assert!(s.modules.values().flat_map(|m| &m.cases).all(|c| !c.pass));
    assert_eq!(s.written_by, tfa::status_types::WRITER);
    assert!(!s.all_pass());
}

#[test]
fn vendored_core_identical() {
    let n = project().join("native");
    for d in ["fta-core", "fta-core-build"] {
        let (a, b) = (root().join("native").join(d), n.join(d));
        let (mut fa, mut fb) = (vec![], vec![]);
        files(&a, &a, &mut fa);
        files(&b, &b, &mut fb);
        fa.sort();
        fb.sort();
        assert_eq!(fa, fb, "{d}: file lists differ");
        for f in &fa {
            assert_eq!(std::fs::read(a.join(f)).unwrap(), std::fs::read(b.join(f)).unwrap(), "{d}/{}", f.display());
        }
    }
}

#[test]
fn worktree_has_no_reference() {
    let p = project();
    let c = Contract::load(&fixture("contract.yaml")).unwrap();
    for m in ["sim", "obs", "policy", "algo", "datapath"] {
        let wt = p.join(".tfa/wt").join(m);
        assert!(wt.join("contract.yaml").exists(), "{m}: worktree missing");
        let dir = &c.modules[m].dir;
        assert!(wt.join(dir).join("kernels").is_dir(), "{m}: no slots in worktree");
        let mut fs = vec![];
        files(&wt, &wt, &mut fs);
        for f in &fs {
            let s = f.to_string_lossy().replace('\\', "/");
            assert!(!s.ends_with(".py") && !s.starts_with(".tfa") && !s.contains("truth") && !s.contains("heldout"), "{m}: {s} visible to the worker");
        }
    }
    // modules without kernels get no worker
    assert!(!p.join(".tfa/wt/verify").exists() && !p.join(".tfa/wt/runner").exists());
}

#[test]
fn regenerate_keeps_slot_files() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let p = project();
    let f = p.join("native/algo/kernels/gae.cu");
    let orig = std::fs::read_to_string(&f).unwrap();
    std::fs::write(&f, orig.replace("// SLOT BODY: empty - fill it.", "// worker code")).unwrap();
    let (code, out) = tfa(p, &["native", "new"]);
    assert_eq!(code, 1, "second run without --force must refuse: {out}");
    let (code, out) = tfa(p, &["native", "new", "--force"]);
    assert_eq!(code, 0, "{out}");
    assert!(std::fs::read_to_string(&f).unwrap().contains("// worker code"), "slot overwritten");
    std::fs::write(&f, orig).unwrap();
}

#[test]
fn bad_contract_is_refused() {
    let dir = std::env::temp_dir().join(format!("tfa_d2_bad_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("native")).unwrap();
    std::fs::create_dir_all(dir.join(".tfa/baseline")).unwrap();
    std::fs::copy(fixture("spec.yaml"), dir.join(".tfa/baseline/spec.yaml")).unwrap();
    let mut c = Contract::load(&fixture("contract.yaml")).unwrap();
    c.dims.insert("n_env".into(), 2.into());
    c.save(&dir.join("native/contract.yaml")).unwrap();
    let (code, out) = tfa(&dir, &["native", "new"]);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("problem-size") && !dir.join("native/Cargo.toml").exists(), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn skeleton_builds() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let n = project().join("native");
    let (ok, out) = cargo(&n, &["build", "--workspace", "--all-targets"]);
    assert!(ok, "{out}");
}

#[test]
fn wrong_dtype_fails_to_compile() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let n = project().join("native");
    if !Path::new(&std::env::var("CUDA_PATH").unwrap_or_default()).join("bin").exists() && Command::new("nvcc").arg("--version").output().is_err() {
        eprintln!("skip: no CUDA toolkit");
        return;
    }
    let f = n.join("sim/kernels/sim_step.cu");
    let orig = std::fs::read_to_string(&f).unwrap();
    let bad = orig.replacen("float* __restrict__ state_inout", "double* __restrict__ state_inout", 1);
    assert_ne!(bad, orig);
    std::fs::write(&f, &bad).unwrap();
    let (ok, out) = cargo(&n, &["build", "-p", "fta-sim"]);
    std::fs::write(&f, &orig).unwrap();
    assert!(!ok, "a slot with the wrong dtype must not compile");
    assert!(out.contains("sim_step") && (out.contains("incompatible") || out.contains("cannot be used")), "{out}");
    // the Rust side is typed as well: an f32 view cannot feed an i32 argument
    let lib = std::fs::read_to_string(n.join("gen/src/contract_gen.rs")).unwrap();
    assert!(lib.contains("pub state_inout: *mut f32,") && lib.contains("pub act_buf_in: *const i32,"));
}

#[test]
fn empty_slot_fails_its_l1_with_sentinel() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if Command::new("nvidia-smi").arg("-L").output().map(|o| !o.status.success()).unwrap_or(true) {
        eprintln!("skip: no GPU");
        return;
    }
    let n = project().join("native");
    assert!(n.join("obs/tests/cases/observe_t0.safetensors").exists());
    let (ok, out) = cargo(&n, &["test", "-p", "fta-obs", "--test", "observe"]);
    assert!(!ok, "empty slot passed its L1:\n{out}");
    assert!(out.contains("FAIL L1 obs.observe_t0  buffer=obs_buf[0]") && out.contains("hint: sentinel left -> output never written"), "{out}");
    assert!(out.contains("owner: native/obs/kernels/observe.cu"), "{out}");
    // a correct body passes (sentinels gone, values match, batch independence holds)
    let f = n.join("obs/kernels/observe.cu");
    let orig = std::fs::read_to_string(&f).unwrap();
    let body = "    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;\n    if (e >= FTA_N_ENV) return;\n    for (int j = 0; j < FTA_OBS; j++) obs_buf_out[obs_buf_at(idx, e, j)] = state_in[state_at(e, j)];\n";
    std::fs::write(&f, orig.replace("    // SLOT BODY: empty - fill it.\n", body)).unwrap();
    let (ok, out2) = cargo(&n, &["test", "-p", "fta-obs", "--test", "observe"]);
    // a body that writes env e into env 0's row too breaks batch independence
    let cross = body.replace("state_in[state_at(e, j)];", "state_in[state_at(e, j)] + (e == 0 ? state_in[state_at(FTA_N_ENV - 1, j)] * 1e-3f : 0.f);");
    std::fs::write(&f, orig.replace("    // SLOT BODY: empty - fill it.\n", &cross)).unwrap();
    let (ok3, out3) = cargo(&n, &["test", "-p", "fta-obs", "--test", "observe"]);
    std::fs::write(&f, &orig).unwrap();
    assert!(ok, "correct body failed:\n{out2}");
    assert!(!ok3, "cross-env read passed:\n{out3}");
}

#[test]
fn generated_l2_outputs_l3_and_rng_call_plan() {
    let n = project().join("native");
    let rs = std::fs::read_to_string(n.join("gen/src/contract_gen.rs")).unwrap();
    // single-kernel L1 cases give L2 its boundary outputs; the case's row becomes the run-time row
    assert!(rs.contains(r#"("sim_step", &[("physics_step/out/0", "state")]),"#), "{rs}");
    assert!(rs.contains(r#"("observe", &[("observe/out/0", "obs_buf[idx]")]),"#), "{rs}");
    assert!(rs.contains(r#"("policy_value", &[("policy_forward/out/1", "val_buf[idx]")]),"#), "{rs}");
    assert!(rs.contains("pub const L3_BUFFERS: &[(&str, &str, Option<&str>)] = &[\n];"), "{rs}");
    assert!(rs.contains("pub ctl: *const u8,"));
    let h = std::fs::read_to_string(n.join("gen/contract_gen.cuh")).unwrap();
    assert!(h.contains("constexpr unsigned long long FTA_RESET_DONE_CALLS_PER_STEP = 128ull;\nconstexpr bool FTA_RESET_DONE_RNG_IN_REPEAT = true;"), "{h}");
    assert!(h.contains("constexpr unsigned long long FTA_ITER_SETUP_CALLS_PER_STEP = 1ull;\nconstexpr bool FTA_ITER_SETUP_RNG_IN_REPEAT = false;"), "{h}");
    assert!(h.contains("return (ctl ? ctl->step : 0ull) * calls_per_step"), "{h}");
    let k = std::fs::read_to_string(n.join("sim/kernels/reset_done.cu")).unwrap();
    assert!(k.contains("const FtaStepCtl* __restrict__ ctl") && k.contains("fta_rng_call(rng_<site>, ctl, idx, FTA_RESET_DONE_CALLS_PER_STEP"), "{k}");
}

/// A probe slot writes its RNG call number and index; three replays of the captured graph must
/// see calls 0, 1, 2 (the device step), and the generated `Slots::l3` returns them.
#[test]
fn rng_call_advances_with_device_step_in_graph() {
    if Command::new("nvidia-smi").arg("-L").output().map(|o| !o.status.success()).unwrap_or(true) {
        eprintln!("skip: no GPU");
        return;
    }
    let dir = std::env::temp_dir().join(format!("tfa_d2_rng_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("native")).unwrap();
    let mut c = Contract::load(&fixture("contract.yaml")).unwrap();
    let mut probe = c.buffer("lr").unwrap().clone();
    probe.name = "rng_probe".into();
    probe.shape = vec![2.into()];
    probe.truth = Some("l3/inv/rng_call".into());
    c.buffers.push(probe);
    c.kernels.iter_mut().find(|k| k.name == "iter_setup").unwrap().writes.push("rng_probe".into());
    c.save(&dir.join("native/contract.yaml")).unwrap();
    let mut spec = tfa::spec_types::Spec::load(&fixture("spec.yaml")).unwrap();
    spec.invariants.push(tfa::spec_types::Invariant { name: "inv/rng_call".into(), kind: "per_step".into(), text: String::new() });
    spec.save(&dir.join(".tfa/baseline/spec.yaml")).unwrap();
    let (code, out) = tfa(&dir, &["native", "new"]);
    assert_eq!(code, 0, "{out}");
    let n = dir.join("native");
    let f = n.join("algo/kernels/iter_setup.cu");
    let body = "    if (blockIdx.x == 0 && threadIdx.x == 0) {\n        rng_probe_out[0] = (float)fta_rng_call(rng_train_iteration_permutation, ctl, idx, FTA_ITER_SETUP_CALLS_PER_STEP, FTA_ITER_SETUP_RNG_IN_REPEAT);\n        rng_probe_out[1] = (float)idx;\n    }\n";
    let src = std::fs::read_to_string(&f).unwrap().replace("    // SLOT BODY: empty - fill it.\n", body);
    std::fs::write(&f, src).unwrap();
    let vin = dir.join("verify_in");
    std::fs::create_dir_all(&vin).unwrap();
    std::fs::write(vin.join("cases.json"), r#"{"cases":[{"name":"l3","layer":"L3","iters":3}]}"#).unwrap();
    let o = Command::new("cargo")
        .current_dir(&n)
        .args(["run", "-q", "-p", "fta-app", "--", "--fta-verify"])
        .env("CARGO_TARGET_DIR", n.join("target"))
        .env("FTA_CUDA_ARCHS", "sm_120")
        .env("FTA_VERIFY_IN", &vin)
        .env("FTA_VERIFY_OUT", dir.join("verify_out"))
        .output()
        .unwrap();
    let log = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    let done = std::fs::read_to_string(dir.join("verify_out/DONE")).unwrap_or_else(|_| panic!("no DONE:\n{log}"));
    assert!(done.contains("\"errors\":{}"), "{done}\n{log}");
    let t = st::load(&dir.join("verify_out/l3.safetensors")).unwrap();
    let v = t["inv/rng_call"].f64s().unwrap();
    // [call, idx] per iteration: fresh call number each graph replay; top-level kernel after the
    // rollout repeat runs with idx = t_len
    assert_eq!(v, vec![0.0, 128.0, 1.0, 128.0, 2.0, 128.0], "{log}");
    let _ = std::fs::remove_dir_all(&dir);
}
