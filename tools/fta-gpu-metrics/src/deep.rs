//! Deep mode, injection side: loaded into the target by `fta-gpu-metrics-inject` (CUDA_INJECTION64_PATH)
//! during fta-prof's second, short pass (`run --mode deep`).
//!
//! 1. Range phase: driver-API launch callbacks; launches of the selected kernels (regex on the demangled
//!    name) are wrapped in a kernel-replay auto range ([`DeepProfiler`]), `launches` each, with the
//!    [`sets::DEEP`] metrics. Launch statistics (`launch__waves_per_multiprocessor`, theoretical occupancy,
//!    registers) come from the occupancy API on the launch config, no replay.
//! 2. SASS phase (`sass_s`): SASS metrics by binary patching (lazy: only kernels launched in the window),
//!    instruction-level `smsp__sass_inst_executed` / `smsp__sass_thread_inst_executed` per PC; ends once the
//!    first two selected kernels have run.
//! 3. PC-sampling phase (`pc_s` seconds, continuous mode): stall-reason histograms for the same kernels.
//! 4. Hot instructions: the top PCs of each selected kernel with stalls, SASS counts and source file:line
//!    (`cuptiGetSassToSourceCorrelation` on cubins captured from MODULE_LOADED; needs `-lineinfo`); their
//!    cubins are written next to `out` so fta-prof can disassemble the PCs.
//! 5. Writes [`DeepOut`] JSON to `out` (tmp + rename; fta-prof waits for the file, then stops the target).
//!
//! Every phase is bounded: range phase ends when all `expect` kernels are profiled, or at 60 % of
//! `budget`; PC phase ends after `pc_s`; a watchdog writes whatever exists at `budget`.
//!
//! Env: `FTA_GPU_METRICS_OUT` (required), `FTA_GPU_METRICS_KERNELS` (regex, default all),
//! `FTA_GPU_METRICS_NKERNELS` (expected kernel count, 0 = unknown), `FTA_GPU_METRICS_SET` (comma list,
//! default [`sets::DEEP`]), `FTA_GPU_METRICS_BUDGET_S` (default 10), `FTA_GPU_METRICS_LAUNCHES` (default 1),
//! `FTA_GPU_METRICS_PC_S` (default min(1, budget/4); 0 = off), `FTA_GPU_METRICS_SASS_S` (default
//! min(0.5, budget/8); 0 = off), `FTA_GPU_METRICS_HOT` (hot PCs per kernel, default 8).

use crate::ffi::{self, CallbackData, CUcontext};
use crate::pcsamp::{PcAgg, PcSampler};
use crate::sass::{SassAgg, SassCollector};
use crate::range::DeepProfiler;
use crate::{sets, sol};
use fta_prof_model::{demangle::demangle, KernelStat};
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_char, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct DeepCfg {
    pub out: PathBuf,
    pub kernels: String,
    pub expect: usize,
    pub metrics: Vec<String>,
    pub budget: Duration,
    pub launches: u32,
    pub pc: Duration,
    pub sass: Duration,
    pub hot: usize,
}

impl DeepCfg {
    pub fn from_env() -> DeepCfg {
        let v = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty());
        let budget = v("FTA_GPU_METRICS_BUDGET_S").and_then(|s| s.parse::<f64>().ok()).unwrap_or(10.0).max(0.5);
        DeepCfg {
            out: v("FTA_GPU_METRICS_OUT").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(format!("fta-metrics-{}.json", std::process::id()))),
            kernels: v("FTA_GPU_METRICS_KERNELS").unwrap_or_else(|| ".*".into()),
            expect: v("FTA_GPU_METRICS_NKERNELS").and_then(|s| s.parse().ok()).unwrap_or(0),
            metrics: v("FTA_GPU_METRICS_SET").map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
                .unwrap_or_else(|| sets::DEEP.iter().map(|s| s.to_string()).collect()),
            budget: Duration::from_secs_f64(budget),
            launches: v("FTA_GPU_METRICS_LAUNCHES").and_then(|s| s.parse().ok()).unwrap_or(1).max(1),
            pc: Duration::from_secs_f64(v("FTA_GPU_METRICS_PC_S").and_then(|s| s.parse::<f64>().ok()).unwrap_or((budget / 4.0).min(1.0)).max(0.0)),
            sass: Duration::from_secs_f64(v("FTA_GPU_METRICS_SASS_S").and_then(|s| s.parse::<f64>().ok()).unwrap_or((budget / 8.0).min(0.5)).max(0.0)),
            hot: v("FTA_GPU_METRICS_HOT").and_then(|s| s.parse().ok()).unwrap_or(8),
        }
    }
}

/// Result file written by the injection and read by fta-prof.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DeepOut {
    pub kernels: Vec<KernelStat>,
    pub errors: Vec<String>,
    pub device: String,
    /// Replay passes per profiled launch.
    pub passes: u32,
    pub profiler_ms: f64,
    pub range_ms: f64,
    pub pc_ms: f64,
    pub pc_samples: u64,
    pub wall_ms: f64,
    pub sass_ms: f64,
    /// Hottest instructions (by PC samples) of each selected kernel.
    pub hot: Vec<HotPc>,
    /// false when the watchdog / exit wrote partial results.
    pub complete: bool,
}

/// One hot instruction: PC → SASS (fta-prof disassembles `cubin` at `pc_offset`) → source line.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HotPc {
    /// demangled kernel name (as in the trace)
    pub kernel: String,
    /// symbol name in the cubin
    pub function: String,
    pub cubin_crc: u64,
    pub pc_offset: u64,
    pub samples: u64,
    /// share of this kernel's PC samples
    pub frac: f64,
    pub stall: BTreeMap<String, u32>,
    /// instruction-level SASS metrics at this PC (empty when the SASS phase did not cover the kernel)
    pub sass: BTreeMap<String, u64>,
    /// "dir/file:line" from the cubin's line table, if built with -lineinfo / -G
    pub source: Option<String>,
    /// the instruction's cubin, written next to the result file
    pub cubin: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase { Range, SassPending, Sass, PcPending, Pc, Done }

struct Dev { sms: u32, max_warps_per_sm: u32, name: String }

struct St {
    cfg: DeepCfg,
    filter: regex::Regex,
    t0: Instant,
    phase: Phase,
    deep: DeepProfiler,
    kernels: Vec<KernelStat>,
    launch: BTreeMap<String, BTreeMap<String, f64>>,
    names: HashMap<usize, (String, bool)>,
    dev: Option<Dev>,
    last_new: Instant,
    range_end: Option<Instant>,
    pc: Option<PcSampler>,
    pc_t0: Option<Instant>,
    pc_agg: Option<PcAgg>,
    sass: Option<SassCollector>,
    sass_t0: Option<Instant>,
    sass_end: Option<Instant>,
    sass_seen: Vec<String>,
    sass_agg: Option<SassAgg>,
    errors: Vec<String>,
}

const CUBIN_CAP: usize = 512 << 20;

static ST: Mutex<Option<St>> = Mutex::new(None);
/// cubins from MODULE_LOADED (capped at `CUBIN_CAP` bytes in total)
static CUBINS: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
static DEBUG: AtomicBool = AtomicBool::new(false);
macro_rules! dlog { ($($a:tt)*) => { if DEBUG.load(Ordering::Relaxed) { eprintln!("fta-gpu-metrics: {}", format!($($a)*)); } } }
static DONE: AtomicBool = AtomicBool::new(false);
thread_local! {
    static IN_CB: Cell<bool> = const { Cell::new(false) };
    static PROFILING: Cell<bool> = const { Cell::new(false) };
}

#[repr(C)] struct LaunchParams { f: *mut c_void, grid: [u32; 3], block: [u32; 3], smem: u32 }
#[repr(C)] struct LaunchConfig { grid: [u32; 3], block: [u32; 3], smem: u32 }
#[repr(C)] struct LaunchExParams { config: *const LaunchConfig, f: *mut c_void }

/// (function, grid, block, dynamic smem) of a driver launch callback, when the cbid has that layout.
unsafe fn launch_config(cbid: u32, params: *const c_void) -> Option<(*mut c_void, [u32; 3], [u32; 3], u32)> {
    if params.is_null() { return None; }
    match cbid {
        307 | 442 | 477 | 478 => { let p = &*(params as *const LaunchParams); Some((p.f, p.grid, p.block, p.smem)) }
        652 | 653 => {
            let p = &*(params as *const LaunchExParams);
            if p.config.is_null() { return None; }
            let c = &*p.config;
            Some((p.f, c.grid, c.block, c.smem))
        }
        _ => None,
    }
}

impl St {
    fn device(&mut self) {
        if self.dev.is_some() { return; }
        let Ok(c) = ffi::cuda() else { return };
        unsafe {
            let mut d = 0;
            if (c.cuCtxGetDevice)(&mut d) != 0 { return; }
            let (mut sms, mut thr) = (0, 0);
            let _ = (c.cuDeviceGetAttribute)(&mut sms, 16, d); // MULTIPROCESSOR_COUNT
            let _ = (c.cuDeviceGetAttribute)(&mut thr, 39, d); // MAX_THREADS_PER_MULTIPROCESSOR
            let mut buf = [0 as c_char; 256];
            let _ = (c.cuDeviceGetName)(buf.as_mut_ptr(), 255, d);
            self.dev = Some(Dev { sms: sms.max(0) as u32, max_warps_per_sm: (thr.max(0) / 32) as u32, name: ffi::cstr(buf.as_ptr()) });
        }
    }

    /// Launch statistics from the occupancy API (what ncu's "Launch Statistics"/"Occupancy" compute).
    fn launch_stats(&mut self, name: &str, cfg: (*mut c_void, [u32; 3], [u32; 3], u32)) {
        if self.launch.contains_key(name) { return; }
        let (f, g, b, smem) = cfg;
        let (Some(dev), Ok(c)) = (self.dev.as_ref(), ffi::cuda()) else { return };
        let threads = b.iter().map(|&x| x.max(1)).product::<u32>();
        let blocks = g.iter().map(|&x| x.max(1) as f64).product::<f64>();
        let mut m = BTreeMap::new();
        m.insert("launch__grid_size".to_string(), blocks);
        m.insert("launch__block_size".to_string(), threads as f64);
        m.insert("launch__shared_mem_per_block_dynamic".to_string(), smem as f64);
        unsafe {
            let mut regs = 0;
            // runtime launches hand the driver a CUkernel (lazy loading); attributes need the CUfunction
            let mut f = f;
            if (c.cuFuncGetAttribute)(&mut regs, 4 /*NUM_REGS*/, f) == 400 /*INVALID_HANDLE*/ {
                let mut g = std::ptr::null_mut();
                if (c.cuKernelGetFunction)(&mut g, f) == 0 { f = g; }
            }
            if (c.cuFuncGetAttribute)(&mut regs, 4 /*NUM_REGS*/, f) == 0 { m.insert("launch__registers_per_thread".into(), regs as f64); }
            let mut local = 0;
            if (c.cuFuncGetAttribute)(&mut local, 3 /*LOCAL_SIZE_BYTES*/, f) == 0 { m.insert("fta__local_bytes_per_thread".into(), local as f64); }
            let mut bps = 0;
            if (c.cuOccupancyMaxActiveBlocksPerMultiprocessor)(&mut bps, f, threads as i32, smem as usize) == 0 && bps > 0 && dev.sms > 0 {
                m.insert("launch__occupancy_limit_blocks".into(), bps as f64);
                m.insert("launch__waves_per_multiprocessor".into(), blocks / (bps as f64 * dev.sms as f64));
                if dev.max_warps_per_sm > 0 {
                    let w = (bps as u32 * threads.div_ceil(32)) as f64;
                    m.insert("sm__maximum_warps_per_active_cycle_pct".into(), 100.0 * w / dev.max_warps_per_sm as f64);
                }
            }
        }
        self.launch.insert(name.to_string(), m);
    }

    fn name_of(&mut self, sym: *const c_char) -> (String, bool) {
        let key = sym as usize;
        if let Some(v) = self.names.get(&key) { return v.clone(); }
        let n = demangle(&ffi::cstr(sym));
        let want = self.filter.is_match(&n);
        self.names.insert(key, (n.clone(), want));
        (n, want)
    }

    fn range_budget(&self) -> Duration { self.cfg.budget.mul_f64(0.6) }

    fn end_range_phase(&mut self) {
        dlog!("end range phase: done={} errors={:?}", self.deep.kernels_done(), self.deep.errors);
        self.deep.finish(&mut self.kernels);
        self.deep.close();
        self.errors.append(&mut self.deep.errors);
        let d = crate::range::dropped_metrics();
        if !d.is_empty() { self.errors.push(format!("metrics unavailable on this context, dropped: {}", d.join(","))); }
        self.range_end = Some(Instant::now());
        // PC sampling before SASS patching: patched kernels are sampled as different code (no cubin / line match)
        self.phase = if !self.cfg.pc.is_zero() { Phase::PcPending } else if !self.cfg.sass.is_zero() { Phase::SassPending } else { Phase::Done };
    }

    fn after_sass(&self) -> Phase { Phase::Done }

    /// Enable SASS metrics from the PC worker thread (launch callbacks stop arriving once PC sampling ran).
    fn start_sass(&mut self, ctx: CUcontext) -> bool {
        let dev_idx = unsafe { let mut x = 0; if let Ok(c) = ffi::cuda() { let _ = (c.cuCtxGetDevice)(&mut x); } x.max(0) as u32 };
        match SassCollector::enable(ctx, dev_idx, crate::sass::DEFAULT) {
            Ok(sc) => { dlog!("sass enabled (worker)"); self.sass = Some(sc); self.sass_t0 = Some(Instant::now()); self.phase = Phase::Sass; true }
            Err(e) => { self.errors.push(format!("sass metrics: {e}")); self.phase = Phase::Done; false }
        }
    }

    fn end_sass_phase(&mut self) {
        if let Some(sc) = self.sass.take() {
            if let Ok(c) = ffi::cuda() { unsafe { let _ = (c.cuCtxSynchronize)(); } }
            match sc.disable() { Ok(a) => self.sass_agg = Some(a), Err(e) => self.errors.push(format!("sass metrics: {e}")) }
        }
        self.sass_end = Some(Instant::now());
        self.phase = self.after_sass();
    }

    fn on_enter(&mut self, ctx: CUcontext, cbid: u32, d: &CallbackData) {
        self.device();
        let (name, want) = self.name_of(d.symbolName);
        if self.phase == Phase::Range {
            let elapsed = self.t0.elapsed();
            let all = self.cfg.expect > 0 && self.deep.kernels_done() >= self.cfg.expect;
            let quiet = self.cfg.expect == 0 && self.deep.kernels_done() > 0 && self.last_new.elapsed() > Duration::from_secs(1);
            if all || quiet || self.deep.failed() || elapsed >= self.range_budget() { self.end_range_phase(); }
        }
        if want { if let Some(cfg) = unsafe { launch_config(cbid, d.functionParams) } { self.launch_stats(&name, cfg); } }
        if self.phase == Phase::SassPending {
            let dev_idx = unsafe { let mut x = 0; if let Ok(c) = ffi::cuda() { let _ = (c.cuCtxGetDevice)(&mut x); } x.max(0) as u32 };
            match SassCollector::enable(ctx, dev_idx, crate::sass::DEFAULT) {
                Ok(sc) => { dlog!("sass enabled"); self.sass = Some(sc); self.sass_t0 = Some(Instant::now()); self.phase = Phase::Sass; }
                Err(e) => { self.errors.push(format!("sass metrics: {e}")); self.sass_end = Some(Instant::now()); self.phase = self.after_sass(); }
            }
        }
        if self.phase == Phase::Sass {
            // up to two selected kernels; the launch that ends the phase is not patched (disable comes first)
            let want_n = if self.cfg.expect > 0 { self.cfg.expect.min(2) } else { 1 };
            let over = self.sass_t0.is_some_and(|t| t.elapsed() >= self.cfg.sass) || self.t0.elapsed() >= self.cfg.budget.mul_f64(0.7);
            if self.sass_seen.len() >= want_n || over { self.end_sass_phase(); }
            else if want && !self.sass_seen.contains(&name) { self.sass_seen.push(name.clone()); }
        }
        match self.phase {
            Phase::Range if want => {
                let dev_idx = unsafe { let mut x = 0; if let Ok(c) = ffi::cuda() { let _ = (c.cuCtxGetDevice)(&mut x); } x.max(0) as usize };
                let before = self.deep.kernels_done();
                dlog!("range enter {name} dev {dev_idx}");
                if self.deep.on_launch_enter(ctx, dev_idx, &name) {
                    PROFILING.with(|p| p.set(true));
                    if self.deep.kernels_done() > before { self.last_new = Instant::now(); }
                }
            }
            Phase::PcPending => {
                dlog!("enable pc sampling");
                match PcSampler::enable(ctx, &Default::default()) {
                    Ok(p) => {
                        dlog!("pc enabled");
                        self.pc = Some(p); self.pc_t0 = Some(Instant::now()); self.phase = Phase::Pc;
                        // CUPTI stops delivering our launch callbacks once PC sampling is enabled
                        // (observed with CUPTI 2026.3), so polling and disable run on a timer thread.
                        let left = self.cfg.pc.min(self.cfg.budget.saturating_sub(self.t0.elapsed()));
                        spawn_pc_worker(ctx as usize, left);
                    }
                    Err(e) => { dlog!("pc enable failed: {e}"); self.errors.push(format!("pc sampling: {e}")); self.phase = Phase::Done; }
                }
            }
            _ => {}
        }
        if self.phase == Phase::Done { self.write(true); }
    }

    fn stop_pc(&mut self) {
        if let Some(p) = self.pc.take() {
            let polled = p.agg.clone();
            match p.disable() {
                Ok(a) => self.pc_agg = Some(a),
                Err(e) => { self.errors.push(format!("pc disable: {e}")); self.pc_agg = Some(polled); }
            }
        }
        self.phase = Phase::Done;
    }

    fn out(&mut self, complete: bool) -> DeepOut {
        let mut ks = self.kernels.clone();
        let mut pc_samples = 0;
        let agg = self.pc_agg.as_ref().or(self.pc.as_ref().map(|p| &p.agg));
        if let Some(a) = agg {
            pc_samples = a.total_samples;
            let mut tmp = Vec::new();
            a.fill(&mut tmp);
            for t in tmp {
                let n = demangle(&t.name);
                if !self.filter.is_match(&n) { continue; }
                let k = entry(&mut ks, &n);
                k.stall = t.stall;
                k.metrics.extend(t.metrics);
            }
        }
        if let Some(a) = &self.sass_agg {
            let mut tmp = Vec::new();
            a.fill(&mut tmp);
            for t in tmp { let n = demangle(&t.name); if self.filter.is_match(&n) { entry(&mut ks, &n).metrics.extend(t.metrics); } }
        }
        for (n, m) in &self.launch { entry(&mut ks, n).metrics.extend(m.iter().map(|(k, v)| (k.clone(), *v))); }
        let hot = agg.map(|a| self.hot_pcs(a)).unwrap_or_default();
        if let Some(peak) = self.dev.as_ref().and_then(|d| sol::peak_for(&d.name)) {
            for k in ks.iter_mut() {
                let (Some(&t), Some(&b)) = (k.metrics.get("gpu__time_duration.sum"), k.metrics.get("fta__dram_bytes")) else { continue };
                let fl = k.metrics.get("fta__flops_fp32").copied().unwrap_or(0.0) + k.metrics.get("fta__flops_fp16").copied().unwrap_or(0.0);
                if t > 0.0 { k.sol = Some(sol::sol(b, fl, t as u64, &peak)); }
            }
        }
        let range_end = self.range_end.unwrap_or_else(Instant::now);
        DeepOut {
            kernels: ks, errors: self.errors.iter().chain(self.deep.errors.iter()).cloned().collect(),
            device: self.dev.as_ref().map(|d| d.name.clone()).unwrap_or_default(),
            passes: self.kernels.iter().find_map(|k| k.metrics.get("fta__replay_passes")).copied().unwrap_or(0.0) as u32,
            profiler_ms: self.kernels.iter().find_map(|k| k.metrics.get("fta__profiler_ms_total")).copied().unwrap_or(0.0),
            range_ms: range_end.duration_since(self.t0).as_secs_f64() * 1e3,
            pc_ms: self.pc_t0.map(|t| t.elapsed().min(self.cfg.pc).as_secs_f64() * 1e3).unwrap_or(0.0),
            pc_samples, wall_ms: self.t0.elapsed().as_secs_f64() * 1e3, complete,
            sass_ms: match (self.sass_t0, self.sass_end) { (Some(a), Some(b)) => b.duration_since(a).as_secs_f64() * 1e3, _ => 0.0 },
            hot,
        }
    }

    /// Top PCs per selected kernel → source line (CUPTI line table of the captured cubin) + SASS counts;
    /// writes each referenced cubin next to the result file.
    fn hot_pcs(&self, a: &PcAgg) -> Vec<HotPc> {
        let cubins = match CUBINS.lock() { Ok(g) => g, Err(p) => p.into_inner() };
        let mut by_crc: HashMap<u64, Option<usize>> = HashMap::new();
        let mut out = Vec::new();
        let dir = self.cfg.out.parent().map(|p| p.to_path_buf()).unwrap_or_default();
        for (ki, func) in a.kernels.iter().enumerate() {
            let kernel = demangle(func);
            if !self.filter.is_match(&kernel) { continue; }
            let nr = a.reasons.len();
            let total: u64 = a.kernel_counts[ki * nr..(ki + 1) * nr].iter().sum();
            if total == 0 { continue; }
            for (crc, off, n, h) in a.hot_pcs(func, self.cfg.hot) {
                let cb = *by_crc.entry(crc).or_insert_with(|| cubins.iter().position(|c| crate::pcsamp::cubin_crc(c) == Some(crc)));
                let source = cb.and_then(|i| crate::pcsamp::sass_to_source(&cubins[i], func, off)).filter(|(f, l)| *l > 0 && !f.is_empty()).map(|(f, l)| format!("{f}:{l}"));
                let cubin = cb.and_then(|i| {
                    let p = dir.join(format!("cubin_{crc:016x}.cubin"));
                    (p.exists() || std::fs::write(&p, &cubins[i]).is_ok()).then(|| p.display().to_string())
                });
                let sass = self.sass_agg.as_ref().and_then(|s| s.pcs.get(func)).and_then(|m| m.iter().find(|((c, p), _)| *c as u64 == (crc & 0xffff_ffff) && *p as u64 == off)).map(|(_, v)| v.clone()).unwrap_or_default();
                out.push(HotPc { kernel: kernel.clone(), function: func.clone(), cubin_crc: crc, pc_offset: off, samples: n, frac: n as f64 / total as f64, stall: h, sass, source, cubin });
            }
        }
        out
    }

    fn write(&mut self, complete: bool) {
        if DONE.swap(true, Ordering::SeqCst) { return; }
        dlog!("write complete={complete} -> {}", self.cfg.out.display());
        let o = self.out(complete);
        let tmp = self.cfg.out.with_extension("tmp");
        let r = serde_json::to_vec(&o).map_err(|e| e.to_string())
            .and_then(|b| std::fs::write(&tmp, b).map_err(|e| e.to_string()))
            .and_then(|_| std::fs::rename(&tmp, &self.cfg.out).map_err(|e| e.to_string()));
        if let Err(e) = r { eprintln!("fta-gpu-metrics: cannot write {}: {e}", self.cfg.out.display()); }
    }

    /// Exit / context destroy / watchdog: finish whatever phase is running and write.
    /// `ctx_alive`: called from the context-destroy callback (CUPTI / CUDA still usable, so profiler sessions
    /// and SASS patching are shut down properly). From atexit the context may already be gone: calling the
    /// range profiler / SASS disable then is undefined, so only the result file is written.
    fn finalize(&mut self, ctx_alive: bool) {
        if ctx_alive {
            if self.phase == Phase::Range { self.end_range_phase(); }
            if self.phase == Phase::Sass { self.end_sass_phase(); }
        } else if matches!(self.phase, Phase::Range | Phase::Sass) {
            self.errors.push(format!("target exited in phase {:?}; profiler not torn down by us", self.phase));
        }
        // PC sampling is owned by the timer thread; at exit / context teardown only report what it polled.
        let complete = self.phase != Phase::Pc;
        if !complete { self.errors.push("target exited during PC sampling; partial samples".into()); }
        self.phase = Phase::Done;
        self.write(complete);
    }
}

fn entry<'a>(ks: &'a mut Vec<KernelStat>, name: &str) -> &'a mut KernelStat {
    let i = match ks.iter().position(|k| k.name == name) {
        Some(i) => i,
        None => { ks.push(KernelStat { name: name.to_string(), ..Default::default() }); ks.len() - 1 }
    };
    &mut ks[i]
}

unsafe extern "C" fn callback(_u: *mut c_void, domain: u32, cbid: u32, cbdata: *const c_void) {
    if DONE.load(Ordering::Relaxed) || cbdata.is_null() { return; }
    // Lazy module loading happens inside our own launch handling (occupancy / attribute queries), i.e. while
    // IN_CB is set and ST is locked: keep cubins in their own lock, ahead of the reentrancy guard.
    if domain == ffi::CB_DOMAIN_RESOURCE && cbid == ffi::CBID_RESOURCE_MODULE_LOADED {
        let rd = &*(cbdata as *const ffi::ResourceData);
        if rd.resourceDescriptor.is_null() { return; }
        let m = &*(rd.resourceDescriptor as *const ffi::ModuleResourceData);
        dlog!("module loaded: {} bytes", m.cubinSize);
        let mut g = match CUBINS.lock() { Ok(g) => g, Err(p) => p.into_inner() };
        let have: usize = g.iter().map(|c| c.len()).sum();
        if !m.pCubin.is_null() && m.cubinSize > 0 && have + m.cubinSize <= CUBIN_CAP {
            g.push(std::slice::from_raw_parts(m.pCubin as *const u8, m.cubinSize).to_vec());
        }
        return;
    }
    // CUPTI / CUDA calls made from inside this callback can re-enter it on the same thread.
    if IN_CB.with(|f| f.replace(true)) { return; }
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut g = match ST.lock() { Ok(g) => g, Err(p) => p.into_inner() };
        let Some(st) = g.as_mut() else { return };
        if domain == ffi::CB_DOMAIN_DRIVER_API {
            let d = &*(cbdata as *const CallbackData);
            dlog!("cb driver {cbid} site {} sym {}", d.callbackSite, ffi::cstr(d.symbolName));
            if d.callbackSite == ffi::API_ENTER { st.on_enter(d.context, cbid, d); }
            else if PROFILING.with(|p| p.replace(false)) { st.deep.on_launch_exit(); }
        } else if domain == ffi::CB_DOMAIN_RESOURCE && cbid == ffi::CBID_RESOURCE_CONTEXT_DESTROY_STARTING {
            st.finalize(true);
        }
    }));
    if r.is_err() { eprintln!("fta-gpu-metrics: panic in callback"); }
    IN_CB.with(|f| f.set(false));
}

fn spawn_pc_worker(ctx: usize, dur: Duration) {
    let r = std::thread::Builder::new().name("fta-metrics-pc".into()).spawn(move || {
        if let Ok(c) = ffi::cuda() { unsafe { let _ = (c.cuCtxSetCurrent)(ctx as CUcontext); } }
        let end = Instant::now() + dur;
        loop {
            std::thread::sleep(Duration::from_millis(100).min(end.saturating_duration_since(Instant::now())));
            if DONE.load(Ordering::Relaxed) { return; }
            let mut g = match ST.lock() { Ok(g) => g, Err(p) => p.into_inner() };
            let Some(st) = g.as_mut() else { return };
            if Instant::now() >= end {
                dlog!("pc stop");
                st.stop_pc();
                let sass = st.cfg.sass.min(st.cfg.budget.mul_f64(0.9).saturating_sub(st.t0.elapsed()));
                if sass.is_zero() || !st.start_sass(ctx as CUcontext) { st.write(true); return; }
                drop(g);
                std::thread::sleep(sass);
                let mut g = match ST.lock() { Ok(g) => g, Err(p) => p.into_inner() };
                let Some(st) = g.as_mut() else { return };
                if DONE.load(Ordering::Relaxed) { return; }
                st.end_sass_phase();
                st.write(true);
                return;
            }
            if let Some(p) = st.pc.as_mut() { if let Err(e) = p.poll() { st.errors.push(format!("pc poll: {e}")); } }
        }
    });
    if let Err(e) = r { eprintln!("fta-gpu-metrics: pc thread: {e}"); }
}

extern "C" fn at_exit() {
    dlog!("atexit");
    if DONE.load(Ordering::Relaxed) { return; }
    let mut g = match ST.lock() { Ok(g) => g, Err(p) => p.into_inner() };
    if let Some(st) = g.as_mut() { st.finalize(false); }
}
extern "C" { fn atexit(cb: extern "C" fn()) -> std::os::raw::c_int; }

/// Subscribe to launch + context callbacks and arm the budget watchdog. Called by `InitializeInjection`.
pub fn init(cfg: DeepCfg) -> Result<(), String> {
    DEBUG.store(std::env::var_os("FTA_GPU_METRICS_DEBUG").is_some(), Ordering::Relaxed);
    dlog!("init {cfg:?}");
    let c = ffi::cupti()?;
    dlog!("cupti {}", c.path.display());
    let filter = regex::Regex::new(&cfg.kernels).map_err(|e| format!("FTA_GPU_METRICS_KERNELS: {e}"))?;
    let m: Vec<&str> = cfg.metrics.iter().map(|s| s.as_str()).collect();
    let mut deep = DeepProfiler::new(&cfg.kernels, &m)?;
    deep.max_launches_per_kernel = cfg.launches;
    deep.budget = cfg.budget.mul_f64(0.6);
    let budget = cfg.budget;
    let now = Instant::now();
    *ST.lock().map_err(|e| e.to_string())? = Some(St {
        cfg, filter, t0: now, phase: Phase::Range, deep, kernels: Vec::new(), launch: BTreeMap::new(), names: HashMap::new(), dev: None,
        last_new: now, range_end: None, pc: None, pc_t0: None, pc_agg: None,
        sass: None, sass_t0: None, sass_end: None, sass_seen: Vec::new(), sass_agg: None, errors: Vec::new(),
    });
    let (sub_f, en_cb) = (c.cuptiSubscribe.ok_or("cuptiSubscribe missing")?, c.cuptiEnableCallback.ok_or("cuptiEnableCallback missing")?);
    unsafe {
        let mut sub: *mut c_void = std::ptr::null_mut();
        let r = sub_f(&mut sub, callback, std::ptr::null_mut());
        if r != 0 { return Err(format!("cuptiSubscribe: {} ({r}) — another CUPTI subscriber active?", c.err_str(r))); }
        for id in ffi::DRIVER_LAUNCH_CBIDS { en_cb(1, sub, ffi::CB_DOMAIN_DRIVER_API, id); }
        en_cb(1, sub, ffi::CB_DOMAIN_RESOURCE, ffi::CBID_RESOURCE_CONTEXT_DESTROY_STARTING);
        en_cb(1, sub, ffi::CB_DOMAIN_RESOURCE, ffi::CBID_RESOURCE_MODULE_LOADED);
        atexit(at_exit);
    }
    // Watchdog: the target may stop launching kernels; write whatever exists when the budget ends.
    std::thread::Builder::new().name("fta-metrics-watchdog".into()).spawn(move || {
        std::thread::sleep(budget);
        if DONE.load(Ordering::Relaxed) { return; }
        let mut g = match ST.lock() { Ok(g) => g, Err(p) => p.into_inner() };
        if let Some(st) = g.as_mut() {
            // Range/PC calls need the target's context current; only flush what was already decoded.
            if st.phase == Phase::Pc { if let Some(p) = st.pc.as_mut() { let _ = p.poll(); } }
            st.errors.push(format!("budget {:.1}s reached in phase {:?}", budget.as_secs_f64(), st.phase));
            st.write(false);
        }
    }).map_err(|e| e.to_string())?;
    Ok(())
}
