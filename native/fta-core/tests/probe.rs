mod common;
use common::*;
use fta_core::io::{self, Tensor, Tensors};
use fta_core::probe::{graph_check, kbench, kbench_cases};
use fta_core::runner::*;
use fta_core::stream::{Ctx, Stream};
use fta_core::tile::{self, Policy};
use fta_core::types::*;
use fta_core::verify_harness::Case;
use std::path::PathBuf;

const E: usize = 1024;

#[derive(Clone, Copy, PartialEq)]
enum Fix {
    Clean,
    SyncInStep,
    HostState,
}

struct Toy {
    ctx: Ctx,
    fix: Fix,
    bufs: Vec<BufDesc>,
    kernels: Vec<KernelDesc>,
    order: Vec<Step>,
    calls: std::sync::atomic::AtomicU64,
}

impl Toy {
    fn new(ctx: Ctx, fix: Fix) -> Toy {
        let bufs = vec![
            BufDesc { name: "x", dtype: DType::F32, layout: Layout::RowMajor, shape: &[E, 4], offset: 0, bytes: E * 16, env_axis: Some(0), owner: "sim" },
            BufDesc { name: "y", dtype: DType::F32, layout: Layout::RowMajor, shape: &[E, 4], offset: E * 16, bytes: E * 16, env_axis: Some(0), owner: "sim" },
        ];
        let kernels = vec![KernelDesc { name: "sim_step", module: "sim", stream: 0, rng: &[], rng_once: &[], captured: true, loop_n: 1 }];
        Toy { ctx, fix, bufs, kernels, order: vec![Step::Kernel(0)], calls: std::sync::atomic::AtomicU64::new(0) }
    }
}

impl Slots for Toy {
    fn arena_bytes(&self) -> usize {
        E * 32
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
    fn launch(&self, _k: usize, base: u64, _idx: i64, _rng: &[RngArg], _flags: u64, stream: *mut std::ffi::c_void) -> Result<(), String> {
        let s = unsafe { Stream::borrow_raw(stream) };
        let x = unsafe { Dev::<f32>::from_raw(base, E * 4) };
        let y = unsafe { Dev::<f32>::from_raw(base + (E * 16) as u64, E * 4) };
        let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        match self.fix {
            Fix::Clean => tile::copy(&self.ctx, &s, y, x, Policy::Default).map_err(|e| e.0),
            Fix::SyncInStep => {
                tile::copy(&self.ctx, &s, y, x, Policy::Default).map_err(|e| e.0)?;
                s.sync().map_err(|e| e.0)
            }
            Fix::HostState => {
                let src = if n % 2 == 0 { x } else { y };
                let dst = if n % 2 == 0 { y } else { x };
                tile::copy(&self.ctx, &s, dst, src, Policy::Default).map_err(|e| e.0)
            }
        }
    }
}

fn field<'a>(line: &'a str, key: &str) -> &'a str {
    let k = format!("\"{key}\":");
    let at = line.find(&k).unwrap_or_else(|| panic!("{key} missing in {line}")) + k.len();
    let rest = &line[at..];
    let end = rest.find([',', '}']).unwrap_or(rest.len());
    &rest[..end]
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fta_probe_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn kbench_case_filter_is_l1_for_the_kernel() {
    let c = |n: &str, l: &str, r: &[&str]| Case { name: n.into(), layer: l.into(), run: r.iter().map(|s| s.to_string()).collect(), ..Default::default() };
    let all = vec![c("a_t0", "L1", &["a"]), c("a_t0~p1", "L1", &["a"]), c("b_t0", "L1", &["b", "a"]), c("l2", "L2", &["a"]), c("a_t1", "L1", &["a"])];
    let got: Vec<String> = kbench_cases(&all, "a", 2).into_iter().map(|c| c.name).collect();
    assert_eq!(got, vec!["a_t0", "b_t0"]);
}

#[test]
fn graph_check_clean_step_passes() {
    let Some(ctx) = gpu() else { return };
    let _g = serial();
    let toy = Toy::new(ctx, Fix::Clean);
    let mut r = Runner::new(Ctx::new(fta_core::stream::Device::Cuda(0)).unwrap(), &toy, 0, 0).unwrap();
    let line = graph_check(&mut r, 5).unwrap();
    assert_eq!(field(&line, "capture_ok"), "true", "{line}");
    assert_eq!(field(&line, "replay_equals_eager"), "true", "{line}");
    assert_eq!(field(&line, "syncs_in_capture"), "0", "{line}");
}

#[test]
fn graph_check_catches_stream_synchronize_inside_step() {
    let Some(ctx) = gpu() else { return };
    let _g = serial();
    let toy = Toy::new(ctx, Fix::SyncInStep);
    let mut r = Runner::new(Ctx::new(fta_core::stream::Device::Cuda(0)).unwrap(), &toy, 0, 0).unwrap();
    let line = graph_check(&mut r, 5).unwrap();
    assert_eq!(field(&line, "capture_ok"), "false", "{line}");
    assert_ne!(field(&line, "syncs_in_capture"), "0", "{line}");
}

#[test]
fn graph_check_catches_launch_time_host_state() {
    let Some(ctx) = gpu() else { return };
    let _g = serial();
    let toy = Toy::new(ctx, Fix::HostState);
    let mut r = Runner::new(Ctx::new(fta_core::stream::Device::Cuda(0)).unwrap(), &toy, 0, 0).unwrap();
    let up: Vec<f32> = (0..E * 4).map(|i| i as f32).collect();
    let line = {
        r.init_state().unwrap();
        let d = r.arena.get(r.main).slice(0, E * 16).cast::<f32>();
        r.ctx.upload(r.s(), d, &up).unwrap();
        graph_check(&mut r, 2).unwrap()
    };
    assert_eq!(field(&line, "capture_ok"), "true", "{line}");
    assert_eq!(field(&line, "replay_equals_eager"), "false", "{line}");
}

#[test]
fn kbench_times_the_kernel_on_staged_l1_case() {
    let Some(ctx) = gpu() else { return };
    let _g = serial();
    let root = tmpdir("kbench");
    let vin = root.join("verify_in");
    let mut ins = Tensors::new();
    let x: Vec<f32> = (0..E * 4).map(|i| i as f32).collect();
    ins.insert("x".into(), Tensor::from_slice(vec![E, 4], &x));
    io::st_write(&vin.join("inputs/sim_step_t0.safetensors"), &ins).unwrap();
    std::fs::write(vin.join("cases.json"), r#"{"cases":[{"name":"sim_step_t0","layer":"L1","module":"sim","run":["sim_step"],"inputs":{"x":"inputs/sim_step_t0.safetensors#x"},"outputs":["y"],"iters":1,"seed":0}],"replay":[],"rng_dir":"rng"}"#).unwrap();
    let toy = Toy::new(ctx, Fix::Clean);
    let mut r = Runner::new(Ctx::new(fta_core::stream::Device::Cuda(0)).unwrap(), &toy, 0, 0).unwrap();
    let t0 = std::time::Instant::now();
    let line = kbench(&mut r, Some(&vin), "sim_step", 10, 4).unwrap();
    assert!(t0.elapsed().as_secs_f64() < 2.0);
    assert!(line.starts_with("FTA_KBENCH "), "{line}");
    assert_eq!(field(&line, "source"), "\"l1\"", "{line}");
    let us = &line[line.find("\"us\":[").unwrap() + 6..line.rfind(']').unwrap()];
    let v: Vec<f64> = us.split(',').map(|s| s.parse().unwrap()).collect();
    assert_eq!(v.len(), 10);
    assert!(v.iter().all(|&t| t > 0.0 && t < 1e5), "{v:?}");
    assert!(kbench(&mut r, Some(&vin), "nope", 1, 1).is_err());
}
