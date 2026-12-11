//! A4 runner template: graph capture, sentinel verify harness, batch independence, replay, read guard.
mod common;
use common::*;
use fta_core::io::{self, Json, Tensor, Tensors};
use fta_core::philox::{philox_fill, Dist, StepSrc};
use fta_core::replay::Replay;
use fta_core::runner::*;
use fta_core::stream::{Ctx, Device, Stream};
use fta_core::tile::{self, Policy};
use fta_core::types::*;
use fta_core::verify_harness::{parse_cases, run_verify_dirs, VerifyHarness};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const E: usize = 64;

#[derive(Clone, Copy, PartialEq)]
enum SimMode {
    Good,
    Empty,
    Leaky,
}

/// Toy program: `sim_step` (module sim) writes y from x, `noise` (module policy) fills z.
struct Toy {
    ctx: Ctx,
    mode: SimMode,
    bufs: Vec<BufDesc>,
    kernels: Vec<KernelDesc>,
    order: Vec<Step>,
}
impl Toy {
    fn new(mode: SimMode) -> Toy {
        let bufs = vec![
            BufDesc { name: "x", dtype: DType::F32, layout: Layout::RowMajor, shape: &[E, 4], offset: 0, bytes: E * 16, env_axis: Some(0), owner: "sim" },
            BufDesc { name: "y", dtype: DType::F32, layout: Layout::RowMajor, shape: &[E, 4], offset: E * 16, bytes: E * 16, env_axis: Some(0), owner: "sim" },
            BufDesc { name: "z", dtype: DType::F32, layout: Layout::RowMajor, shape: &[E], offset: E * 32, bytes: E * 4, env_axis: Some(0), owner: "policy" },
        ];
        let kernels = vec![
            KernelDesc { name: "sim_step", module: "sim", stream: 0, rng: &[], captured: true },
            KernelDesc { name: "noise", module: "policy", stream: 0, rng: &["noise.uniform"], captured: true },
        ];
        Toy { ctx: Ctx::new(Device::Cuda(0)).unwrap(), mode, bufs, kernels, order: vec![Step::Kernel(0), Step::Kernel(1)] }
    }
}
impl Slots for Toy {
    fn arena_bytes(&self) -> usize {
        E * 36
    }
    fn buffers(&self) -> &[BufDesc] {
        &self.bufs
    }
    fn kernels(&self) -> &[KernelDesc] {
        &self.kernels
    }
    fn order(&self) -> &[Step] {
        &self.order
    }
    fn events(&self) -> &[(usize, usize)] {
        &[]
    }
    fn streams(&self) -> &[&'static str] {
        &["main"]
    }
    fn launch(&self, k: usize, base: u64, _idx: i64, rng: &[RngArg], _flags: u64, stream: *mut std::ffi::c_void) -> Result<(), String> {
        let s = unsafe { Stream::borrow_raw(stream) };
        let x = unsafe { Dev::<f32>::from_raw(base, E * 4) };
        let y = unsafe { Dev::<f32>::from_raw(base + (E * 16) as u64, E * 4) };
        let z = unsafe { Dev::<f32>::from_raw(base + (E * 32) as u64, E) };
        let r = match (k, self.mode) {
            (0, SimMode::Good) => tile::copy(&self.ctx, &s, y, x, Policy::Default),
            (0, SimMode::Empty) => Ok(()),
            // env e's output lands in env e+1's row: cross-env write
            (0, SimMode::Leaky) => tile::copy(&self.ctx, &s, y.slice(4, (E - 1) * 4), x.slice(0, (E - 1) * 4), Policy::Default).and_then(|_| tile::copy(&self.ctx, &s, y.slice(0, 4), x.slice(0, 4), Policy::Default)),
            (1, _) => philox_fill(&self.ctx, &s, z, E, 1, rng[0].seed, rng[0].site, StepSrc::Host(0), Dist::Uniform),
            _ => Ok(()),
        };
        r.map_err(|e| e.0)
    }
    fn l2_outputs(&self, k: usize) -> Vec<(String, String)> {
        if k == 0 {
            vec![("sim_step/out/y".into(), "y".into())]
        } else {
            vec![]
        }
    }
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fta_runner_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// verify_in with one L1 case `sim_step_t0` (x staged, y output) + a truth dir next to it.
fn stage(root: &Path, x: &[f32], replay: Option<&[f32]>) -> PathBuf {
    let vin = root.join("verify_in");
    let mut ins = Tensors::new();
    ins.insert("x".into(), Tensor::from_slice(vec![E, 4], x));
    io::st_write(&vin.join("inputs/sim_step_t0.safetensors"), &ins).unwrap();
    if let Some(r) = replay {
        let mut o = Tensors::new();
        o.insert("y".into(), Tensor::from_slice(vec![E, 4], r));
        io::st_write(&vin.join("replay/sim_step_t0.safetensors"), &o).unwrap();
    }
    let cases = format!(
        r#"{{"cases":[{{"name":"sim_step_t0","layer":"L1","module":"sim","run":["sim_step"],"inputs":{{"x":"inputs/sim_step_t0.safetensors#x"}},"outputs":["y"],"iters":1,"seed":0}}],"replay":[{}],"rng_dir":"rng"}}"#,
        if replay.is_some() { "\"sim\"" } else { "" }
    );
    std::fs::write(vin.join("cases.json"), cases).unwrap();
    // truth the binary must never open
    let mut t = Tensors::new();
    t.insert("sim_step/out/y@0".into(), Tensor::from_slice(vec![E, 4], x));
    io::st_write(&root.join("truth/seed0.safetensors"), &t).unwrap();
    vin
}

fn verify_opts() -> Opts {
    let mut o = Opts::parse(&["--fta-verify".to_string()], u64::MAX).unwrap();
    o.replay.clear();
    o
}

fn read_y(out: &Path) -> Vec<u32> {
    let ts = io::st_read(&out.join("sim_step_t0.safetensors")).unwrap();
    ts["y"].data.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn json_and_safetensors_roundtrip() {
    let j = Json::parse(r#"{"a":[1,2.5,"x\"y"],"b":{"c":null,"d":true}}"#).unwrap();
    assert_eq!(Json::parse(&j.dump()).unwrap(), j);
    let mut ts = Tensors::new();
    ts.insert("w".into(), Tensor::from_slice(vec![3], &[1.0f32, 2.0, 3.0]));
    ts.insert("i".into(), Tensor::from_slice(vec![2], &[7i32, -1]));
    let b = io::st_bytes(&ts, &BTreeMap::new());
    let hlen = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    assert_eq!((8 + hlen) % 64, 0, "data section 64-byte aligned");
    assert_eq!(io::st_parse(&b).unwrap().0, ts);
    let st = parse_cases(&Json::parse(r#"{"cases":[{"name":"a~env3","layer":"L1","module":"sim","run":["k"],"inputs":{"x[0]":"f#t"},"outputs":["y"],"iters":2,"seed":5}],"replay":["sim"],"rng_dir":"rng"}"#).unwrap()).unwrap();
    assert_eq!((st.cases[0].inputs["x[0]"].as_str(), st.cases[0].seed, st.replay[0].as_str()), ("f#t", 5, "sim"));
}

#[test]
#[ignore = "gpu"]
fn runner_captures_single_graph() {
    let _serial = serial();
    let Some(ctx) = gpu() else { return };
    let toy = Toy::new(SimMode::Good);
    let mut r = Runner::new(ctx, &toy, u64::MAX, 7).unwrap();
    let x = randv(E * 4, 1);
    r.ctx.upload(r.s(), r.arena.get(r.main).slice(0, E * 16).cast::<f32>(), &x).unwrap();
    r.capture().unwrap();
    assert_eq!(r.device_step().unwrap(), 0, "warm-up step undone by snapshot/restore");
    fta_core::guard::reset();
    let before = fta_core::guard::counters();
    for _ in 0..10 {
        r.step().unwrap();
    }
    let after = fta_core::guard::counters();
    r.ctx.sync().unwrap();
    assert_eq!(r.stats.graph_launches, 10);
    assert_eq!(r.stats.step_syncs, 0, "host syncs inside steps");
    assert_eq!(after.syncs - before.syncs, 0);
    assert_eq!(after.d2h - before.d2h, 0);
    assert!(r.stats.graph_nodes >= 3, "sim_step + noise + step_advance captured ({} nodes)", r.stats.graph_nodes);
    assert_eq!(r.device_step().unwrap(), 10);
    let y = r.ctx.download(r.s(), r.arena.get(r.main).slice(E * 16, E * 16).cast::<f32>()).unwrap();
    assert_eq!(y, x);
    // full --fta-final path: verify phase (graph == eager bitwise, red zones) then measured phase
    let toy2 = Toy::new(SimMode::Good);
    let mut r2 = Runner::new(Ctx::new(Device::Cuda(0)).unwrap(), &toy2, u64::MAX, 7).unwrap();
    let st = r2.run_final(2000, 10).unwrap();
    assert_eq!(st.step_syncs, 0);
    bench_out("runner", &format!("toy step (copy + philox + step_advance = {} graph nodes): {:.2} us/step over 2000 graph launches", st.graph_nodes, st.ms * 1e3 / 2000.0));
}

#[test]
#[ignore = "gpu"]
fn sentinel_left_untouched_fails() {
    let _serial = serial();
    let Some(ctx) = gpu() else { return };
    let root = tmpdir("sentinel");
    let vin = stage(&root, &randv(E * 4, 2), None);
    let out = root.join("verify_out");
    let toy = Toy::new(SimMode::Empty);
    run_verify_dirs(ctx, &toy, &verify_opts(), &vin, &out).unwrap();
    let y = read_y(&out);
    assert!(y.iter().all(|&b| b == 0x7FC0_A5A5), "empty slot must leave the sentinel in every output element");
    let done = Json::parse(&std::fs::read_to_string(out.join("DONE")).unwrap()).unwrap();
    assert_eq!(done.get("cases_run").unwrap().str_list(), vec!["sim_step_t0"]);
    // and the good slot overwrites every sentinel
    let toy = Toy::new(SimMode::Good);
    run_verify_dirs(Ctx::new(Device::Cuda(0)).unwrap(), &toy, &verify_opts(), &vin, &out).unwrap();
    assert!(read_y(&out).iter().all(|&b| b != 0x7FC0_A5A5));
    assert_eq!(Json::parse(&std::fs::read_to_string(out.join("DONE")).unwrap()).unwrap().get("deterministic"), Some(&Json::Bool(true)));
}

#[test]
#[ignore = "gpu"]
fn batch_independence_detects_cross_env_write() {
    let _serial = serial();
    let Some(_ctx) = gpu() else { return };
    let root = tmpdir("batch");
    let vin = stage(&root, &randv(E * 4, 3), None);
    let st = parse_cases(&Json::parse(&std::fs::read_to_string(vin.join("cases.json")).unwrap()).unwrap()).unwrap();
    for (mode, want) in [(SimMode::Leaky, vec!["y".to_string()]), (SimMode::Good, vec![])] {
        let toy = Toy::new(mode);
        let mut r = Runner::new(Ctx::new(Device::Cuda(0)).unwrap(), &toy, u64::MAX, 0).unwrap();
        let mut h = VerifyHarness::new(&mut r, &vin, vec![], "rng");
        assert_eq!(h.batch_independence(&st.cases[0], 5).unwrap(), want);
    }
}

#[test]
#[ignore = "gpu"]
fn replay_module_substitutes_boundary_tensors() {
    let _serial = serial();
    let Some(ctx) = gpu() else { return };
    // L1: the sim slot is empty, yet with sim replayed the output is the recorded boundary tensor
    let root = tmpdir("replay");
    let rec = randv(E * 4, 4);
    let vin = stage(&root, &randv(E * 4, 5), Some(&rec));
    let out = root.join("verify_out");
    let toy = Toy::new(SimMode::Empty);
    run_verify_dirs(ctx, &toy, &verify_opts(), &vin, &out).unwrap();
    assert_eq!(read_y(&out), rec.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let done = Json::parse(&std::fs::read_to_string(out.join("DONE")).unwrap()).unwrap();
    assert_eq!(done.get("replay").unwrap().str_list(), vec!["sim"]);
    // graph mode: the replayed slot becomes a copy_indexed node serving record `step`
    let mut truth = Tensors::new();
    let recs: Vec<Vec<f32>> = (0..3).map(|c| randv(E * 4, 10 + c)).collect();
    for (c, v) in recs.iter().enumerate() {
        truth.insert(format!("sim_step/out/y@{c}"), Tensor::from_slice(vec![E, 4], v));
    }
    let mut r = Runner::new(Ctx::new(Device::Cuda(0)).unwrap(), &toy, u64::MAX, 0).unwrap();
    let rp = Replay::build(&r.ctx, r.s(), &r, &["sim".to_string()], &truth).unwrap();
    r.replay = Some(rp);
    r.capture().unwrap();
    for c in 0..3 {
        r.step().unwrap();
        let y = r.ctx.download(r.s(), r.arena.get(r.main).slice(E * 16, E * 16).cast::<f32>()).unwrap();
        assert_eq!(y, recs[c], "step {c} serves record {c}");
    }
}

#[test]
#[ignore = "gpu"]
fn verify_mode_never_opens_truth() {
    let _serial = serial();
    let Some(ctx) = gpu() else { return };
    let root = tmpdir("guard");
    let vin = stage(&root, &randv(E * 4, 6), None);
    let out = root.join("verify_out");
    io::clear_access_log();
    let toy = Toy::new(SimMode::Good);
    run_verify_dirs(ctx, &toy, &verify_opts(), &vin, &out).unwrap();
    let canon = std::fs::canonicalize(&vin).unwrap();
    let log = io::access_log();
    assert!(!log.is_empty());
    for p in &log {
        assert!(p.starts_with(&canon), "verify mode read {} outside verify_in", p.display());
    }
    assert!(!log.iter().any(|p| p.to_string_lossy().contains("truth")));
    // the read guard itself refuses truth while verify mode is active
    io::restrict_reads(Some(&vin));
    assert!(io::read_file(&root.join("truth/seed0.safetensors")).is_err());
    io::restrict_reads(None);
}
