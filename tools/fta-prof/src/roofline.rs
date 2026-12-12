//! Hierarchical roofline with measured ceilings.
//!
//! Ceilings (per device, measured once and cached on disk, ~1 s of GPU time):
//! - DRAM bandwidth: `fta_gpu_metrics::sol::probe` copy kernel over 2 x 512 MiB
//! - L2 bandwidth: the same copy kernel over a buffer pair that fits in L2 (L2 size / 4 each), best of 20
//! - FP32 FMA throughput: `fta_gpu_metrics::sol::probe` FFMA kernel
//! - L1 bandwidth: `probe::run_l1` (every block re-reads 4 KiB with 128-bit loads); spec estimate SMs x 128 B/clk x boost only without a GPU
//!
//! Kernel points: FLOPs and bytes per call from (in order) range-profiler metrics, contract SOL,
//! divided by the measured mean time per call; for every memory level with known bytes:
//! arithmetic intensity, achieved bandwidth and % of that level's ceiling. The bound is the
//! level (or FP32) with the highest % of ceiling; below 40 % everywhere = latency-bound.
use fta_prof_model::{KernelStat, Session};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Ceilings {
    pub gpu: String,
    /// measured | spec | cached
    pub source: String,
    pub dram_gbs: Option<f64>,
    pub l2_gbs: Option<f64>,
    pub l1_gbs: Option<f64>,
    pub fp32_tflops: Option<f64>,
    pub measured_unix: u64,
    pub probe_ms: f64,
}

pub fn cache_dir() -> PathBuf {
    if let Ok(p) = std::env::var("FTA_PROF_CACHE") { return PathBuf::from(p); }
    let base = std::env::var("LOCALAPPDATA").or_else(|_| std::env::var("XDG_CACHE_HOME")).map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join(".cache"));
    base.join("fta-prof")
}
fn cache_file(gpu: &str) -> PathBuf {
    let n: String = gpu.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    cache_dir().join("ceilings").join(format!("{n}.json"))
}

impl Ceilings {
    pub fn spec(gpu: &str) -> Ceilings {
        match fta_gpu_metrics::sol::peak_for(gpu) {
            Some(p) => Ceilings { gpu: gpu.into(), source: "spec".into(), dram_gbs: Some(p.dram_bw / 1e9), l2_gbs: None, l1_gbs: Some(l1_spec(p.sms, p.boost_mhz)), fp32_tflops: Some(p.fp32_flops / 1e12), ..Default::default() },
            None => Ceilings { gpu: gpu.into(), source: "unknown".into(), ..Default::default() },
        }
    }
    pub fn cached(gpu: &str) -> Option<Ceilings> {
        if gpu.is_empty() { return None; }
        let c: Ceilings = serde_json::from_slice(&std::fs::read(cache_file(gpu)).ok()?).ok()?;
        (c.dram_gbs.is_some() && c.fp32_tflops.is_some()).then_some(c)
    }
    /// Session's stored ceilings, else the on-disk cache, else the spec table.
    pub fn for_session(s: &Session) -> Ceilings {
        let m = &s.meta.ceilings;
        if m.contains_key("dram_gbs") {
            return Ceilings { gpu: s.meta.gpu_name.clone(), source: "measured".into(), dram_gbs: m.get("dram_gbs").copied(), l2_gbs: m.get("l2_gbs").copied(), l1_gbs: m.get("l1_gbs").copied(), fp32_tflops: m.get("fp32_tflops").copied(), ..Default::default() };
        }
        Ceilings::cached(&s.meta.gpu_name).unwrap_or_else(|| Ceilings::spec(&s.meta.gpu_name))
    }
    pub fn to_meta(&self) -> std::collections::BTreeMap<String, f64> {
        [("dram_gbs", self.dram_gbs), ("l2_gbs", self.l2_gbs), ("l1_gbs", self.l1_gbs), ("fp32_tflops", self.fp32_tflops)].into_iter().filter_map(|(k, v)| Some((k.to_string(), v?))).collect()
    }
}

fn l1_spec(sms: u32, mhz: u32) -> f64 { sms as f64 * 128.0 * mhz as f64 * 1e6 / 1e9 }

/// Measured ceilings of device 0, from the cache when present (`force` re-measures).
/// Touches the GPU (CUDA context + ~1 s of probe kernels) only on a cache miss.
pub fn ensure(force: bool) -> Result<Ceilings, String> {
    let name = device_name()?;
    if !force { if let Some(c) = Ceilings::cached(&name) { return Ok(Ceilings { source: "cached".into(), ..c }); } }
    let c = measure(&name)?;
    let f = cache_file(&name);
    std::fs::create_dir_all(f.parent().unwrap()).map_err(|e| e.to_string())?;
    std::fs::write(&f, serde_json::to_vec_pretty(&c).unwrap()).map_err(|e| e.to_string())?;
    Ok(c)
}

pub fn device_name() -> Result<String, String> {
    use fta_gpu_metrics::ffi::{cu, cuda};
    let c = cuda()?;
    unsafe {
        cu((c.cuInit)(0), "cuInit")?;
        let mut buf = [0 as std::ffi::c_char; 256];
        cu((c.cuDeviceGetName)(buf.as_mut_ptr(), 255, 0), "cuDeviceGetName")?;
        Ok(std::ffi::CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned())
    }
}

fn measure(name: &str) -> Result<Ceilings, String> {
    use fta_gpu_metrics::ffi::{cu, cuda};
    use fta_gpu_metrics::sol::probe;
    let t = std::time::Instant::now();
    let d = probe::measure(name)?;
    let c = cuda()?;
    let p = probe::load()?;
    let l2 = unsafe {
        let mut l2b = 0i32;
        cu((c.cuDeviceGetAttribute)(&mut l2b, 38 /* L2_CACHE_SIZE */, 0), "L2 size")?;
        let bytes = ((l2b.max(4 << 20) as usize) / 4) & !0xFFF;
        let (mut a, mut b) = (0u64, 0u64);
        cu((c.cuMemAlloc)(&mut a, bytes), "alloc")?;
        cu((c.cuMemAlloc)(&mut b, bytes), "alloc")?;
        cu((c.cuMemsetD8)(a, 0, bytes), "memset")?;
        let mut best = f64::MAX;
        for _ in 0..20 { best = best.min(probe::run_copy(&p, a, b, bytes)?); }
        let _ = (c.cuMemFree)(a);
        let _ = (c.cuMemFree)(b);
        2.0 * bytes as f64 / best / 1e9
    };
    let l1 = unsafe {
        let mut a = 0u64;
        cu((c.cuMemAlloc)(&mut a, 1 << 16), "alloc")?;
        cu((c.cuMemsetD8)(a, 0, 1 << 16), "memset")?;
        let mut best = 0f64;
        for _ in 0..5 { let (s, b) = probe::run_l1(&p, a, a + 8192, 2048)?; best = best.max(b / s / 1e9); }
        let _ = (c.cuMemFree)(a);
        best
    };
    Ok(Ceilings {
        gpu: name.into(), source: "measured".into(), dram_gbs: Some(d.dram_bw / 1e9), l2_gbs: Some(l2),
        l1_gbs: Some(l1), fp32_tflops: Some(d.fp32_flops / 1e12),
        measured_unix: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        probe_ms: (t.elapsed().as_secs_f64() * 1e4).round() / 10.0,
    })
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Level {
    pub level: String,
    pub bytes: f64,
    /// FLOP / byte at this level
    pub ai: f64,
    pub achieved_gbs: f64,
    pub ceiling_gbs: f64,
    pub pct: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RoofPoint {
    pub kernel: String,
    pub us_per_call: f64,
    pub flops: f64,
    pub achieved_tflops: f64,
    pub fp32_pct: f64,
    pub levels: Vec<Level>,
    /// dram | l2 | l1 | compute | latency
    pub bound: String,
    /// how far the binding ceiling is (x faster possible at 100 % of it)
    pub headroom_x: f64,
    pub source: String,
    pub ceilings: String,
}

fn m(k: &KernelStat, keys: &[&str]) -> Option<f64> { keys.iter().find_map(|x| k.metrics.get(*x).copied()) }

/// Metrics the roofline reads when present (request them in deep mode).
pub const ROOFLINE_METRICS: &[&str] = &["dram__bytes.sum", "lts__t_bytes.sum", "l1tex__t_bytes.sum", "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum", "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum", "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum"];

pub fn point(k: &KernelStat, c: &Ceilings) -> Option<RoofPoint> {
    if k.calls == 0 || k.total_ns == 0 { return None; }
    let secs = k.total_ns as f64 / k.calls as f64 * 1e-9;
    let mut src = vec![];
    let dram = m(k, &["dram__bytes.sum", "fta__dram_bytes"]).map(|x| { src.push("counters"); x })
        .or_else(|| match (m(k, &["dram__bytes_read.sum"]), m(k, &["dram__bytes_write.sum"])) { (Some(r), Some(w)) => Some(r + w), _ => None })
        .or_else(|| k.sol.as_ref().filter(|s| s.bytes > 0.0).map(|s| { src.push("contract"); s.bytes }));
    let l2 = m(k, &["lts__t_bytes.sum"]);
    let l1 = m(k, &["l1tex__t_bytes.sum"]);
    let flops = m(k, &["fta__flops_fp32"]).or_else(|| {
        let f = m(k, &["smsp__sass_thread_inst_executed_op_ffma_pred_on.sum"])? * 2.0;
        Some(f + m(k, &["smsp__sass_thread_inst_executed_op_fadd_pred_on.sum"]).unwrap_or(0.0) + m(k, &["smsp__sass_thread_inst_executed_op_fmul_pred_on.sum"]).unwrap_or(0.0))
    }).or_else(|| k.sol.as_ref().map(|s| s.flops)).unwrap_or(0.0);
    if dram.is_none() && l2.is_none() && l1.is_none() && flops == 0.0 { return None; }
    let mut levels = vec![];
    for (name, bytes, ceil) in [("l1", l1, c.l1_gbs), ("l2", l2, c.l2_gbs), ("dram", dram, c.dram_gbs)] {
        let (Some(b), Some(cg)) = (bytes, ceil) else { continue };
        let gbs = b / secs / 1e9;
        levels.push(Level { level: name.into(), bytes: b, ai: if b > 0.0 { flops / b } else { 0.0 }, achieved_gbs: r1(gbs), ceiling_gbs: r1(cg), pct: r1(100.0 * gbs / cg) });
    }
    let tflops = flops / secs / 1e12;
    let fp32_pct = c.fp32_tflops.map(|p| r1(100.0 * tflops / p)).unwrap_or(0.0);
    let (mut bound, mut best) = ("compute".to_string(), fp32_pct);
    for l in &levels { if l.pct > best { best = l.pct; bound = l.level.clone(); } }
    if best < crate::analyze::LATENCY_PCT { bound = "latency".into(); }
    src.dedup();
    Some(RoofPoint {
        kernel: k.name.clone(), us_per_call: r1(secs * 1e6), flops, achieved_tflops: (tflops * 1e3).round() / 1e3, fp32_pct, levels, bound,
        headroom_x: if best > 0.0 { r1(100.0 / best) } else { 0.0 }, source: src.join("+"), ceilings: c.source.clone(),
    })
}
fn r1(x: f64) -> f64 { (x * 10.0).round() / 10.0 }

pub fn points(s: &Session, c: &Ceilings) -> Vec<RoofPoint> {
    let ks = if s.kernels.is_empty() { s.kernel_totals() } else { s.kernels.clone() };
    ks.iter().filter_map(|k| point(k, c)).take(50).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deep_set_collects_roofline_counters() {
        for m in ROOFLINE_METRICS { assert!(fta_gpu_metrics::sets::DEEP.contains(m), "deep set lacks {m}"); }
    }
    #[test]
    fn hierarchical_point() {
        let c = Ceilings { gpu: "x".into(), source: "measured".into(), dram_gbs: Some(800.0), l2_gbs: Some(3000.0), l1_gbs: Some(20000.0), fp32_tflops: Some(40.0), ..Default::default() };
        // 1 us per call; 0.4 MB DRAM (400 GB/s = 50 %), 2.7 MB L2 (2700 GB/s = 90 %), 2 GFLOP/s... = 0.002 TFLOP
        let mut k = KernelStat { name: "k".into(), calls: 10, total_ns: 10_000, ..Default::default() };
        k.metrics.insert("dram__bytes.sum".into(), 400_000.0);
        k.metrics.insert("lts__t_bytes.sum".into(), 2_700_000.0);
        k.metrics.insert("fta__flops_fp32".into(), 2_000.0);
        let p = point(&k, &c).unwrap();
        assert_eq!(p.bound, "l2", "{p:?}");
        assert_eq!(p.levels.iter().find(|l| l.level == "dram").unwrap().pct, 50.0);
        assert!((p.headroom_x - 1.1).abs() < 0.05);
        // nothing known -> no point
        assert!(point(&KernelStat { name: "z".into(), calls: 1, total_ns: 5, ..Default::default() }, &c).is_none());
        // low everywhere -> latency
        let mut k2 = KernelStat { name: "k2".into(), calls: 1, total_ns: 1_000_000, ..Default::default() };
        k2.metrics.insert("dram__bytes.sum".into(), 1000.0);
        assert_eq!(point(&k2, &c).unwrap().bound, "latency");
    }
    #[test]
    fn cache_roundtrip_and_session_priority() {
        let dir = std::env::temp_dir().join(format!("fta-prof-ceil-{}", std::process::id()));
        std::env::set_var("FTA_PROF_CACHE", &dir);
        let c = Ceilings { gpu: "Fake GPU 9000".into(), source: "measured".into(), dram_gbs: Some(700.0), fp32_tflops: Some(30.0), ..Default::default() };
        let f = cache_file(&c.gpu);
        std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        std::fs::write(&f, serde_json::to_vec(&c).unwrap()).unwrap();
        let mut s = Session::default();
        s.meta.gpu_name = "Fake GPU 9000".into();
        assert_eq!(Ceilings::for_session(&s).dram_gbs, Some(700.0));
        s.meta.ceilings = Ceilings { dram_gbs: Some(650.0), ..c.clone() }.to_meta();
        assert_eq!(Ceilings::for_session(&s).dram_gbs, Some(650.0));
        s.meta = Default::default();
        s.meta.gpu_name = "NVIDIA GeForce RTX 5070 Ti".into();
        assert_eq!(Ceilings::for_session(&s).source, "spec");
        let _ = std::fs::remove_dir_all(dir);
    }
    /// Real probe on the GPU (FTA_GPU_TESTS=1): ceilings are plausible and cached.
    #[test]
    fn gpu_measured_ceilings() {
        if std::env::var("FTA_GPU_TESTS").as_deref() != Ok("1") { return; }
        let c = ensure(true).unwrap();
        eprintln!("{c:?}");
        let (d, l2, f) = (c.dram_gbs.unwrap(), c.l2_gbs.unwrap(), c.fp32_tflops.unwrap());
        let l1 = c.l1_gbs.unwrap();
        let spec = fta_gpu_metrics::sol::peak_for(&c.gpu).map(|s| l1_spec(s.sms, s.boost_mhz));
        eprintln!("l1 measured {l1:.0} GB/s, spec estimate {spec:?}");
        assert!(d > 100.0 && l2 > d && l1 > l2 && f > 1.0, "{c:?}");
        // The probe was checked under ncu: l1tex__t_bytes equals the computed bytes, 100 % hit rate, 96.6 %
        // of L1 peak. Without ncu's clock lock the card boosts past its rated clock (5070 Ti: ~25 TB/s
        // measured vs 22 TB/s spec at 2452 MHz), so allow up to 1.4x the spec estimate.
        if let Some(sp) = spec { assert!(l1 > 0.6 * sp && l1 < 1.4 * sp, "L1 {l1:.0} GB/s vs spec {sp:.0}"); }
        assert_eq!(ensure(false).unwrap().source, "cached");
    }
}
