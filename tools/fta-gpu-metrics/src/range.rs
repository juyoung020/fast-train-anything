//! CUPTI Range Profiler (cupti_range_profiler.h): per-kernel metrics with multi-pass replay.
//!
//! * Kernel replay + auto range: wrap a launch with [`RangeProfiler::start`]/[`RangeProfiler::stop`];
//!   CUPTI replays the kernel internally for every pass. Used by [`DeepProfiler`] from launch callbacks.
//! * User replay + user range: [`RangeProfiler::profile_user`] runs a closure once per pass (in-process
//!   "application replay" of a code region; the closure must be idempotent).
//! * Application replay (whole process re-run per pass) maps to CUPTI_ApplicationReplay; the
//!   driver (fta-prof CLI) re-launches the target with `pass_index` and the saved counter data.

use crate::ffi::{self, ccall, cstr, CUcontext, Cupti};
use crate::host::{Host, ProfilerKind};
use fta_prof_model::KernelStat;
use std::collections::BTreeMap;
use std::ffi::{c_char, CString};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Replay { Kernel, User, Application }

#[derive(Debug, Clone)]
pub struct RangeCfg {
    pub replay: Replay, pub max_ranges: usize, pub pass_index: usize, pub target_nesting_level: u16,
    /// Flush all GPU caches before every replay pass (= ncu's default `--cache-control all`), so
    /// DRAM/L2 counters of later passes are not served from a cache warmed by the previous pass.
    pub flush_caches: bool,
}
impl Default for RangeCfg { fn default() -> Self { Self { replay: Replay::Kernel, max_ranges: 64, pass_index: 0, target_nesting_level: 1, flush_caches: true } } }

/// One profiled range (= one kernel launch in auto-range mode).
#[derive(Debug, Clone, PartialEq)]
pub struct RangeResult { pub name: String, pub values: BTreeMap<String, f64> }

pub fn chip_name(device_index: usize) -> Result<String, String> {
    let c = ffi::cupti()?;
    let mut p = ffi::Device_GetChipName_Params::new();
    p.deviceIndex = device_index;
    ccall!(c, cuptiDeviceGetChipName, &mut p).map_err(|e| e.to_string())?;
    Ok(cstr(p.pChipName))
}

pub fn counter_availability(ctx: CUcontext) -> Result<Vec<u8>, String> {
    let c = ffi::cupti()?;
    let mut p = ffi::Profiler_GetCounterAvailability_Params::new();
    p.ctx = ctx;
    ccall!(c, cuptiProfilerGetCounterAvailability, &mut p).map_err(|e| e.to_string())?;
    let mut img = vec![0u8; p.counterAvailabilityImageSize];
    p.pCounterAvailabilityImage = img.as_mut_ptr();
    ccall!(c, cuptiProfilerGetCounterAvailability, &mut p).map_err(|e| e.to_string())?;
    Ok(img)
}

/// Metrics a fresh host object built with `avail` accepts one at a time: (accepted, rejected).
pub(crate) fn split_available(chip: &str, avail: &[u8], metrics: &[CString]) -> Result<(Vec<CString>, Vec<String>), String> {
    let (mut ok, mut bad) = (Vec::new(), Vec::new());
    for m in metrics {
        let h = Host::new(chip, ProfilerKind::Range, avail.to_vec())?;
        match h.config_image(std::slice::from_ref(m)) { Ok(_) => ok.push(m.clone()), Err(_) => bad.push(m.to_string_lossy().into_owned()) }
    }
    Ok((ok, bad))
}

static DROPPED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
fn dropped_note(bad: &[String]) { if let Ok(mut d) = DROPPED.lock() { d.extend(bad.iter().cloned()); } }
/// Metrics dropped because this context's counter availability rejected them (reported as a note).
pub fn dropped_metrics() -> Vec<String> { DROPPED.lock().map(|d| d.clone()).unwrap_or_default() }

pub(crate) fn profiler_init() -> Result<(), String> {
    let c = ffi::cupti()?;
    let mut p = ffi::Profiler_Initialize_Params::new();
    ccall!(c, cuptiProfilerInitialize, &mut p).map_err(|e| e.to_string())
}

pub struct RangeProfiler {
    c: &'static Cupti,
    obj: *mut std::ffi::c_void,
    host: Host,
    cfg: RangeCfg,
    metrics: Vec<CString>,
    metric_ptrs: Vec<*const c_char>,
    config: Vec<u8>,
    counter_data: Vec<u8>,
    pub passes: u32,
    pending: usize,
    all_submitted: bool,
    pub time_in_profiler: Duration,
    pub ranges_dropped: usize,
    eval_buf: Vec<f64>,
    /// Names for auto ranges, in launch order (CUPTI names auto ranges by index only).
    names: Vec<String>,
}
unsafe impl Send for RangeProfiler {}

impl RangeProfiler {
    /// `ctx` must be current on the calling thread. `device_index` is the CUDA ordinal of `ctx`.
    pub fn new(ctx: CUcontext, device_index: usize, metrics: &[&str], cfg: RangeCfg) -> Result<Self, String> {
        let c = ffi::cupti()?;
        profiler_init()?;
        let chip = chip_name(device_index)?;
        let avail = counter_availability(ctx)?;
        let host = Host::new(&chip, ProfilerKind::Range, avail.clone())?;
        let mut metrics: Vec<CString> = metrics.iter().map(|m| CString::new(*m).unwrap()).collect();
        let (host, mut config) = match host.config_image(&metrics) {
            Ok(img) => (host, img),
            Err(e) => {
                // One metric the counter-availability image of this context rejects fails the whole set
                // (CUPTI_ERROR_INVALID_PARAMETER). Keep the ones that are accepted on their own.
                drop(host);
                let (keep, bad) = split_available(&chip, &avail, &metrics)?;
                if keep.is_empty() { return Err(format!("{e} (no metric available: {bad:?})")); }
                dropped_note(&bad);
                metrics = keep;
                let h = Host::new(&chip, ProfilerKind::Range, avail.clone())?;
                let img = h.config_image(&metrics).map_err(|e| e.to_string())?;
                (h, img)
            }
        };
        let metric_ptrs: Vec<*const c_char> = metrics.iter().map(|m| m.as_ptr()).collect();
        let passes = host.num_passes(&mut config).map_err(|e| e.to_string())?;

        let mut en = ffi::RP_Enable_Params::new();
        en.ctx = ctx;
        en.cacheControlMode = if cfg.flush_caches { 1 /*CUPTI_CACHE_CONTROL_MODE_ALL*/ } else { 0 };
        ccall!(c, cuptiRangeProfilerEnable, &mut en).map_err(|e| e.to_string())?;
        let n = metrics.len();
        let mut rp = RangeProfiler {
            c, obj: en.pRangeProfilerObject, host, cfg, metrics, metric_ptrs, config, counter_data: Vec::new(), passes,
            pending: 0, all_submitted: false, time_in_profiler: Duration::ZERO, ranges_dropped: 0, eval_buf: vec![0.0; n], names: Vec::new(),
        };
        rp.alloc_counter_data()?;
        rp.set_config()?;
        Ok(rp)
    }

    fn alloc_counter_data(&mut self) -> Result<(), String> {
        let mut s = ffi::RP_GetCounterDataSize_Params::new();
        s.pRangeProfilerObject = self.obj;
        s.pMetricNames = self.metric_ptrs.as_ptr();
        s.numMetrics = self.metric_ptrs.len();
        s.maxNumOfRanges = self.cfg.max_ranges;
        s.maxNumRangeTreeNodes = self.cfg.max_ranges as u32;
        ccall!(self.c, cuptiRangeProfilerGetCounterDataSize, &mut s).map_err(|e| e.to_string())?;
        self.counter_data = vec![0u8; s.counterDataSize];
        self.init_counter_data()
    }

    fn init_counter_data(&mut self) -> Result<(), String> {
        let mut i = ffi::RP_CounterDataImageInit_Params::new();
        i.pRangeProfilerObject = self.obj;
        i.counterDataSize = self.counter_data.len();
        i.pCounterData = self.counter_data.as_mut_ptr();
        ccall!(self.c, cuptiRangeProfilerCounterDataImageInitialize, &mut i).map_err(|e| e.to_string())
    }

    fn set_config(&mut self) -> Result<(), String> {
        let mut p = ffi::RP_SetConfig_Params::new();
        p.pRangeProfilerObject = self.obj;
        p.configSize = self.config.len();
        p.pConfig = self.config.as_ptr();
        p.counterDataImageSize = self.counter_data.len();
        p.pCounterDataImage = self.counter_data.as_mut_ptr();
        let (range, replay) = match self.cfg.replay {
            Replay::Kernel => (ffi::CUPTI_AUTO_RANGE, ffi::CUPTI_KERNEL_REPLAY),
            Replay::User => (ffi::CUPTI_USER_RANGE, ffi::CUPTI_USER_REPLAY),
            Replay::Application => (ffi::CUPTI_USER_RANGE, ffi::CUPTI_APPLICATION_REPLAY),
        };
        p.range = range;
        p.replayMode = replay;
        p.maxRangesPerPass = self.cfg.max_ranges;
        p.numNestingLevels = 1;
        p.minNestingLevel = 1;
        p.passIndex = self.cfg.pass_index;
        p.targetNestingLevel = self.cfg.target_nesting_level;
        ccall!(self.c, cuptiRangeProfilerSetConfig, &mut p).map_err(|e| e.to_string())
    }

    pub fn ranges_capacity_left(&self) -> usize { self.cfg.max_ranges.saturating_sub(self.pending) }

    #[inline]
    pub fn start(&mut self) -> Result<(), String> {
        let t = Instant::now();
        let mut p = ffi::RP_Obj_Params::new();
        p.pRangeProfilerObject = self.obj;
        let r = ccall!(self.c, cuptiRangeProfilerStart, &mut p).map_err(|e| e.to_string());
        self.time_in_profiler += t.elapsed();
        r
    }

    /// Start an auto range (kernel replay) for a launch of kernel `name`; `decode` reports it under that name.
    pub fn start_named(&mut self, name: &str) -> Result<(), String> {
        self.start()?;
        self.names.push(name.to_string());
        Ok(())
    }

    /// Returns true when all passes of the current range set were submitted.
    #[inline]
    pub fn stop(&mut self) -> Result<bool, String> {
        let t = Instant::now();
        let mut p = ffi::RP_Stop_Params::new();
        p.pRangeProfilerObject = self.obj;
        let r = ccall!(self.c, cuptiRangeProfilerStop, &mut p).map_err(|e| e.to_string());
        self.time_in_profiler += t.elapsed();
        if r.is_err() && self.names.len() > self.pending { self.names.pop(); }
        r?;
        self.cfg.pass_index = p.passIndex;
        self.all_submitted = p.isAllPassSubmitted != 0;
        self.pending += 1;
        Ok(self.all_submitted)
    }

    pub fn push(&mut self, name: &str) -> Result<(), String> {
        let n = CString::new(name).unwrap();
        let mut p = ffi::RP_PushRange_Params::new();
        p.pRangeProfilerObject = self.obj;
        p.pRangeName = n.as_ptr();
        ccall!(self.c, cuptiRangeProfilerPushRange, &mut p).map_err(|e| e.to_string())
    }
    pub fn pop(&mut self) -> Result<(), String> {
        let mut p = ffi::RP_Obj_Params::new();
        p.pRangeProfilerObject = self.obj;
        ccall!(self.c, cuptiRangeProfilerPopRange, &mut p).map_err(|e| e.to_string())
    }

    /// User replay: run `f` once per pass inside a named user range. Returns passes executed.
    pub fn profile_user(&mut self, name: &str, mut f: impl FnMut()) -> Result<u32, String> {
        let mut n = 0;
        loop {
            self.start()?;
            self.push(name)?;
            f();
            self.pop()?;
            n += 1;
            self.pending = self.pending.saturating_sub(1);
            if self.stop()? { break; }
            if n > 1000 { return Err("range profiler never reported all passes submitted".into()); }
        }
        Ok(n)
    }

    /// Decode collected ranges, evaluate all metrics, re-arm for more ranges.
    pub fn decode(&mut self) -> Result<Vec<RangeResult>, String> {
        let t = Instant::now();
        let mut d = ffi::RP_DecodeData_Params::new();
        d.pRangeProfilerObject = self.obj;
        ccall!(self.c, cuptiRangeProfilerDecodeData, &mut d).map_err(|e| e.to_string())?;
        self.ranges_dropped += d.numOfRangeDropped;
        let mut info = ffi::RP_GetCounterDataInfo_Params::new();
        info.pCounterDataImage = self.counter_data.as_ptr();
        info.counterDataImageSize = self.counter_data.len();
        ccall!(self.c, cuptiRangeProfilerGetCounterDataInfo, &mut info).map_err(|e| e.to_string())?;
        let delim = CString::new("/").unwrap();
        let mut out = Vec::with_capacity(info.numTotalRanges);
        for r in 0..info.numTotalRanges {
            let mut ri = ffi::RP_GetRangeInfo_Params::new();
            ri.pCounterDataImage = self.counter_data.as_ptr();
            ri.counterDataImageSize = self.counter_data.len();
            ri.rangeIndex = r;
            ri.rangeDelimiter = delim.as_ptr();
            let name = match self.names.get(r) {
                Some(n) if self.cfg.replay == Replay::Kernel => n.clone(),
                _ if ccall!(self.c, cuptiRangeProfilerCounterDataGetRangeInfo, &mut ri).is_ok() => cstr(ri.rangeName),
                _ => format!("range{r}"),
            };
            self.host.evaluate(&self.counter_data, r, &self.metric_ptrs, &mut self.eval_buf).map_err(|e| e.to_string())?;
            let values = self.metrics.iter().zip(&self.eval_buf).map(|(m, v)| (m.to_string_lossy().into_owned(), *v)).collect();
            out.push(RangeResult { name, values });
        }
        self.pending = 0;
        self.names.clear();
        self.cfg.pass_index = 0;
        self.init_counter_data()?;
        self.set_config()?;
        self.time_in_profiler += t.elapsed();
        Ok(out)
    }

    pub fn counter_data(&self) -> &[u8] { &self.counter_data }
}

impl Drop for RangeProfiler {
    fn drop(&mut self) {
        let mut p = ffi::RP_Obj_Params::new();
        p.pRangeProfilerObject = self.obj;
        let _ = ccall!(self.c, cuptiRangeProfilerDisable, &mut p);
    }
}

/// Merge range results into per-kernel stats. Metric value = mean over profiled launches of that kernel
/// (`fta__profiled_launches` records how many). Pure; unit-tested.
pub fn aggregate(results: &[RangeResult], kernels: &mut Vec<KernelStat>) {
    let mut acc: BTreeMap<&str, (u64, BTreeMap<&str, f64>)> = BTreeMap::new();
    for r in results {
        let e = acc.entry(r.name.as_str()).or_default();
        e.0 += 1;
        for (k, v) in &r.values { *e.1.entry(k.as_str()).or_insert(0.0) += *v; }
    }
    for (name, (n, sums)) in acc {
        let idx = match kernels.iter().position(|k| k.name == name) {
            Some(i) => i,
            None => { kernels.push(KernelStat { name: name.to_string(), ..Default::default() }); kernels.len() - 1 }
        };
        let k = &mut kernels[idx];
        for (m, s) in sums { k.metrics.insert(m.to_string(), s / n as f64); }
        k.metrics.insert("fta__profiled_launches".into(), n as f64);
        crate::sets::derive(&mut k.metrics);
    }
}

/// Deep mode driver: profiles only launches whose kernel name matches `filter` (and optionally only
/// a top-K allow-list), at most `max_launches_per_kernel` each, within `budget` total profiler time.
/// Call [`DeepProfiler::on_launch_enter`] / [`on_launch_exit`] from driver-API launch callbacks.
pub struct DeepProfiler {
    pub filter: regex::Regex,
    pub allow: Option<Vec<String>>,
    pub max_launches_per_kernel: u32,
    pub budget: Duration,
    pub metrics: Vec<String>,
    pub cfg: RangeCfg,
    seen: BTreeMap<String, u32>,
    rp: Option<RangeProfiler>,
    active: bool,
    pub results: Vec<RangeResult>,
    pub errors: Vec<String>,
}

impl DeepProfiler {
    pub fn new(filter: &str, metrics: &[&str]) -> Result<Self, String> {
        Ok(Self {
            filter: regex::Regex::new(filter).map_err(|e| e.to_string())?, allow: None, max_launches_per_kernel: 1,
            budget: Duration::from_secs(10), metrics: metrics.iter().map(|s| s.to_string()).collect(),
            cfg: RangeCfg::default(), seen: BTreeMap::new(), rp: None, active: false, results: Vec::new(), errors: Vec::new(),
        })
    }

    pub fn wants(&self, name: &str) -> bool {
        if !self.filter.is_match(name) { return false; }
        if let Some(a) = &self.allow { if !a.iter().any(|x| x == name) { return false; } }
        if let Some(rp) = &self.rp { if rp.time_in_profiler >= self.budget { return false; } }
        self.seen.get(name).copied().unwrap_or(0) < self.max_launches_per_kernel
    }

    /// Returns true if profiling was started for this launch.
    pub fn on_launch_enter(&mut self, ctx: CUcontext, device_index: usize, name: &str) -> bool {
        if self.active || !self.wants(name) { return false; }
        if self.rp.is_none() {
            let m: Vec<&str> = self.metrics.iter().map(|s| s.as_str()).collect();
            match RangeProfiler::new(ctx, device_index, &m, self.cfg.clone()) {
                Ok(r) => self.rp = Some(r),
                Err(e) => { self.errors.push(e); self.filter = regex::Regex::new("$^").unwrap(); return false; }
            }
        }
        let rp = self.rp.as_mut().unwrap();
        if rp.ranges_capacity_left() == 0 { self.flush(); }
        let rp = self.rp.as_mut().unwrap();
        match rp.start_named(name) { Ok(()) => { self.active = true; *self.seen.entry(name.to_string()).or_default() += 1; true } Err(e) => { self.errors.push(e); false } }
    }

    pub fn on_launch_exit(&mut self) {
        if !self.active { return; }
        self.active = false;
        if let Some(rp) = self.rp.as_mut() { if let Err(e) = rp.stop() { self.errors.push(e); } }
    }

    pub fn flush(&mut self) {
        if let Some(rp) = self.rp.as_mut() {
            if rp.pending > 0 { match rp.decode() { Ok(r) => self.results.extend(r), Err(e) => self.errors.push(e) } }
        }
    }

    /// Disable the range profiler (after `finish`), e.g. before switching to PC sampling.
    pub fn close(&mut self) { self.rp = None; self.filter = regex::Regex::new("$^").unwrap(); }

    /// Distinct kernels that reached `max_launches_per_kernel` profiled launches.
    pub fn kernels_done(&self) -> usize { self.seen.values().filter(|&&n| n >= self.max_launches_per_kernel).count() }
    /// Profiler could not be created (e.g. no counter permission); no launch will be profiled.
    pub fn failed(&self) -> bool { self.rp.is_none() && !self.errors.is_empty() }

    pub fn passes(&self) -> Option<u32> { self.rp.as_ref().map(|r| r.passes) }
    pub fn time_spent(&self) -> Duration { self.rp.as_ref().map(|r| r.time_in_profiler).unwrap_or_default() }

    /// Flush and write per-kernel metrics into `kernels`.
    pub fn finish(&mut self, kernels: &mut Vec<KernelStat>) {
        self.flush();
        aggregate(&self.results, kernels);
        let (p, t) = (self.passes().unwrap_or(0) as f64, self.time_spent().as_secs_f64() * 1e3);
        for k in kernels.iter_mut() {
            if k.metrics.contains_key("fta__profiled_launches") {
                k.metrics.insert("fta__replay_passes".into(), p);
                k.metrics.insert("fta__profiler_ms_total".into(), t);
            }
        }
    }
}
