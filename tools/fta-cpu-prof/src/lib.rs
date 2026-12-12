//! fta-cpu-prof — CPU-side bottleneck collector for fta-prof.
//!
//! What it measures (see docs/superpowers/specs/2026-12-12-fta-prof-design.md):
//! * stack samples of every thread of a target process (spawned or attached),
//! * thread state per sample: Running / Ready / Waiting{reason} where reason is one of
//!   `gpu-sync`, `lock`, `gil`, `io`, `sleep`, `sync`, `page-fault`, `queue`, `suspended`, `other:<os code>`,
//! * oversubscription (runnable threads > cores), context-switch rate, page faults,
//! * PMU counters (Linux perf_event: cycles/instructions/cache-misses/branch-misses → IPC),
//! * CPython frames recovered out-of-process by reading interpreter memory (3.13/3.14 via `_Py_DebugOffsets`),
//! * per-frame category: python / interpreter / cuda-api / native.
//!
//! Backends (picked by `Cfg::backend`, default `Auto`):
//! * Windows, elevated: ETW kernel session written directly against the Win32 ETW API
//!   (`etw.rs`: SampledProfile + CSwitch + ReadyThread with kernel stack walks, PMC counters
//!   on CSwitch when the CPU exposes them) — the target is never suspended.
//! * Windows, not elevated (or `Backend::UserMode`): user-mode sampler (SuspendThread +
//!   GetThreadContext + own .pdata unwinder, states from NtQuerySystemInformation).
//! * Linux: perf_event_open sampling (callchain) with a /proc fallback.
//!
//! Stopping early: every run has a `StopHandle` (`Cfg::stop`, `Running::stop_handle`);
//! `StopHandle::stop()` ends collection within one sampling period and results are produced
//! from what was collected so far.
//!
//! The hot path stores samples in a preallocated ring (`ring::SampleRing`); frames are
//! interned addresses / ids, symbolised once per unique address.

use fta_prof_model as model;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub mod classify;
pub mod pdb;
pub mod pe;
pub mod unwind;
pub mod pyframes;
pub mod ring;
pub mod symbols;

#[cfg(windows)]
pub mod win;
#[cfg(windows)]
pub mod etw;
#[cfg(target_os = "linux")]
pub mod linux;

pub use classify::{Category, WaitReason};

/// What to profile.
#[derive(Debug, Clone)]
pub enum Target {
    /// Spawn this command line and profile it until it exits (or `duration` ends).
    Spawn(Vec<String>),
    /// Attach to an existing pid.
    Attach(u32),
}

#[derive(Debug, Clone)]
pub struct Cfg {
    pub target: Target,
    /// Sampling frequency in Hz (default 1000). Clamped to 10..=4000.
    pub hz: u32,
    /// Stop after this long (None = until target exits).
    pub duration: Option<Duration>,
    /// Ring capacity (samples). Oldest are overwritten when full.
    pub max_samples: usize,
    /// Max frames per stack.
    pub max_frames: usize,
    /// Recover CPython frames.
    pub python: bool,
    /// Try PMU counters.
    pub pmu: bool,
    /// Extra env for spawned target.
    pub env: Vec<(String, String)>,
    /// Stop collection early (attach or spawn). `None` = only `duration` / target exit stop it.
    pub stop: Option<StopHandle>,
    /// Which collector to use (Windows): `Auto` = ETW kernel session when elevated, else user-mode.
    pub backend: BackendPref,
}

/// Collector selection (Windows; Linux always uses perf_event / procfs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendPref {
    /// ETW when the process is elevated, otherwise the user-mode sampler.
    #[default]
    Auto,
    /// Always the user-mode SuspendThread sampler.
    UserMode,
    /// Require ETW (error if not elevated / the session cannot start).
    Etw,
}

/// Cloneable, thread-safe "stop now" flag for a profiling run. Hand one to `Cfg::stop` (or take
/// it from `Running::stop_handle`) and call `stop()` from any thread — e.g. when fta-prof has
/// seen enough steady-state steps. The run returns within one sampling period with the samples
/// collected so far; an attached target keeps running, a spawned target is killed.
#[derive(Debug, Clone, Default)]
pub struct StopHandle(Arc<AtomicBool>);

impl StopHandle {
    pub fn new() -> Self { Self::default() }
    /// Request the run to end (idempotent).
    pub fn stop(&self) { self.0.store(true, Ordering::Release); }
    pub fn is_stopped(&self) -> bool { self.0.load(Ordering::Acquire) }
}

impl Default for Cfg {
    fn default() -> Self {
        Cfg { target: Target::Attach(0), hz: 1000, duration: None, max_samples: 2_000_000, max_frames: 96, python: true, pmu: true, env: vec![], stop: None, backend: BackendPref::Auto }
    }
}

/// Which collection backend actually ran, and why.
#[derive(Debug, Clone, Serialize, Default)]
pub struct Backend {
    pub name: String,
    pub admin: bool,
    pub reason: String,
}

/// Per-thread time breakdown (in samples and fraction).
#[derive(Debug, Clone, Serialize, Default)]
pub struct ThreadBreakdown {
    pub tid: u64,
    pub name: String,
    pub samples: u64,
    pub running: u64,
    pub ready: u64,
    /// waiting reason -> samples
    pub waiting: BTreeMap<String, u64>,
    /// category -> samples (only for running/ready samples): python / interpreter / cuda-api / native
    pub categories: BTreeMap<String, u64>,
    pub context_switches: u64,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct PmuCounters {
    pub available: bool,
    pub reason: String,
    pub cycles: Option<u64>,
    pub instructions: Option<u64>,
    pub cache_misses: Option<u64>,
    pub branch_misses: Option<u64>,
    pub ipc: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct PythonInfo {
    pub detected: bool,
    pub version: String,
    pub frames_recovered: bool,
    pub reason: String,
}

/// Aggregated result of one CPU profiling run.
#[derive(Debug, Clone, Serialize, Default)]
pub struct CpuReport {
    pub backend: Backend,
    pub pid: u32,
    pub cores: u32,
    pub hz_requested: u32,
    pub hz_achieved: f64,
    pub wall_ns: u64,
    pub ticks: u64,
    pub samples: u64,
    pub dropped: u64,
    /// mean sampler cost per tick (ns) — overhead indicator
    pub sampler_ns_per_tick: f64,
    pub threads: Vec<ThreadBreakdown>,
    /// whole-process state totals (samples)
    pub state_totals: BTreeMap<String, u64>,
    /// category totals over running samples
    pub category_totals: BTreeMap<String, u64>,
    /// observations (Windows: scheduler snapshots, Linux: ticks) where runnable target threads > cores
    pub oversubscribed_ticks: u64,
    /// number of run-queue observations behind `oversubscribed_ticks` / `mean_runnable`
    pub runnable_observations: u64,
    pub max_runnable: u32,
    pub mean_runnable: f64,
    pub system_ready_mean: f64,
    pub context_switches: u64,
    pub context_switch_rate_hz: f64,
    pub page_faults: u64,
    pub page_fault_rate_hz: f64,
    pub pmu: PmuCounters,
    pub python: PythonInfo,
    /// Folded stacks (flame graph format: "a;b;c count"), running+ready samples only.
    pub folded_cpu: Vec<(String, u64)>,
    /// Folded stacks of waiting samples, root prefixed with "[wait:<reason>]".
    pub folded_wait: Vec<(String, u64)>,
    /// Top self (leaf) functions for running samples.
    pub hot_functions: Vec<(String, u64)>,
    /// Innermost Python function of running samples ("where is Python time going").
    pub hot_python_functions: Vec<(String, u64)>,
    pub notes: Vec<String>,
}

impl CpuReport {
    /// Flame graph folded text (`stack count` per line). `include_wait` appends wait stacks.
    pub fn folded_text(&self, include_wait: bool) -> String {
        let mut s = String::new();
        for (k, v) in &self.folded_cpu {
            s.push_str(k);
            s.push(' ');
            s.push_str(&v.to_string());
            s.push('\n');
        }
        if include_wait {
            for (k, v) in &self.folded_wait {
                s.push_str(k);
                s.push(' ');
                s.push_str(&v.to_string());
                s.push('\n');
            }
        }
        s
    }

    /// Findings for the fta-prof analyzer (cpu-oversubscription, lock-contention, python-overhead,
    /// gpu-sync wait, io wait, page faults). `techniques` are ids of `ontology/techniques/*.md`,
    /// ordered like `tfa query --bottleneck <b>` ranks them for the matching vocab bottleneck
    /// (thread-oversubscription, lock-contention, host-sync, dataloader-stall, python-overhead,
    /// memory-capacity); `tests/ontology_ids.rs` checks every id exists.
    pub fn findings(&self) -> Vec<model::Finding> {
        let mut out = vec![];
        let total = self.samples.max(1) as f64;
        let wait = |r: &str| self.threads.iter().map(|t| *t.waiting.get(r).unwrap_or(&0)).sum::<u64>() as f64;
        let obs = self.runnable_observations.max(1) as f64;
        // ETW states come from exact kernel transitions; user-mode states from sampled snapshots
        let exact = self.backend.name == "windows-etw";
        let conf = |base: f64| if exact { (base + 0.1).min(0.95) } else { base };
        let ids = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let mut push = |id: &str, sev: f64, where_: String, evidence: String, tech: &[&str], confidence: f64, action: &str| {
            out.push(model::Finding { id: id.into(), severity: sev, where_, evidence, techniques: ids(tech), confidence, expected_gain: sev.clamp(0.0, 1.0), action: action.into() });
        };
        if self.runnable_observations > 0 && self.oversubscribed_ticks as f64 / obs > 0.05 {
            push("cpu-oversubscription", self.oversubscribed_ticks as f64 / obs, format!("pid {}", self.pid),
                format!("runnable threads > {} cores in {}/{} observations (max {}, mean {:.1})", self.cores, self.oversubscribed_ticks, self.runnable_observations, self.max_runnable, self.mean_runnable),
                &["thread-oversubscription-guard", "batch-outer-parallel-inner-serial", "thread-affinity-pinning", "atomic-chunk-work-stealing", "cgroup-aware-worker-count"],
                conf(0.7), "cap worker threads × inner library threads at the core count (e.g. OMP/MKL/torch threads = 1 inside process pools)");
        }
        let lock = wait("lock");
        if lock / total > 0.05 {
            push("lock-contention", lock / total, top_wait_where(&self.folded_wait, "lock"), format!("{:.0} lock-wait samples / {:.0}", lock, total),
                &["spin-then-sleep-worker-wait", "per-thread-model-data-pool", "per-thread-duplicate-accumulator", "atomic-chunk-work-stealing", "dynamic-work-queue-threads"],
                conf(0.7), "shrink or split the critical section shown in `where`; give each thread its own data instead of a shared lock");
        }
        let gil = wait("gil");
        if gil / total > 0.05 {
            push("lock-contention", gil / total, "CPython GIL".into(), format!("{:.0} GIL-wait samples", gil),
                &["process-pool-episode-parallel", "block-idle-threads-on-queue", "batched-signal-thread", "compiled-hotspot-with-python-fallback"],
                conf(0.6), "move Python-heavy work to processes, or release the GIL in compiled code");
        }
        let gs = wait("gpu-sync");
        if gs / total > 0.05 {
            push("host-sync-in-loop", gs / total, top_wait_where(&self.folded_wait, "gpu-sync"), format!("{:.0} samples blocked in CUDA synchronize APIs", gs),
                &["cuda-graph-capture", "no-host-sync", "jit-whole-step", "async-dispatch-no-sync"],
                conf(0.75), "remove the synchronising call in the step loop (.item()/.cpu()/print/explicit synchronize) or batch it every N steps");
        }
        let io = wait("io");
        if io / total > 0.05 {
            push("data-loader-stall", io / total, top_wait_where(&self.folded_wait, "io"), format!("{:.0} samples in I/O wait", io),
                &["async-prefetch-overlap", "pinned-host-staging", "pretokenized-memmap-dataset", "bounded-prefetch-pump"],
                conf(0.65), "prefetch the next batch on a background worker / pre-convert the dataset to a memory-mappable format");
        }
        let run: u64 = self.category_totals.values().sum();
        let interp = *self.category_totals.get("interpreter").unwrap_or(&0) + *self.category_totals.get("python").unwrap_or(&0);
        if run > 0 && interp as f64 / run as f64 > 0.3 {
            push("python-overhead", interp as f64 / total, self.hot_python_functions.first().or(self.hot_functions.first()).map(|h| h.0.clone()).unwrap_or_default(),
                format!("{}/{} running samples inside the Python interpreter", interp, run),
                &["cuda-graph-capture", "jit-whole-step", "vmap-batching", "codegen-from-model", "torch-compile-fullgraph"],
                if self.python.frames_recovered { conf(0.75) } else { conf(0.55) }, "vectorise or compile the hot Python function shown in `where`");
        }
        if self.page_fault_rate_hz > 50_000.0 {
            push("page-faults", 0.05, format!("pid {}", self.pid), format!("{:.0} page faults/s", self.page_fault_rate_hz),
                &["liveness-buffer-reuse", "scratch-object-reuse", "pinned-host-staging"],
                0.5, "reuse buffers across steps instead of allocating fresh memory");
        }
        out
    }
}

pub(crate) fn should_stop(cfg: &Cfg) -> bool {
    cfg.stop.as_ref().map(|s| s.is_stopped()).unwrap_or(false)
}

fn top_wait_where(folded: &[(String, u64)], reason: &str) -> String {
    let tag = format!("[wait:{reason}]");
    folded.iter().filter(|(k, _)| k.starts_with(&tag)).max_by_key(|(_, v)| *v).map(|(k, _)| {
        // the 3 innermost frames that are not OS plumbing (ntdll/kernelbase/libc …)
        let parts: Vec<&str> = k.split(';').skip(1).filter(|f| !classify::is_system_module(f.split('!').next().unwrap_or(""))).collect();
        parts[parts.len().saturating_sub(3)..].join(";")
    }).unwrap_or_default()
}

/// Result of a raw collection (backend-independent): ring + frame table + counters.
pub struct Collected {
    pub ring: ring::SampleRing,
    pub frames: symbols::FrameTable,
    pub thread_names: HashMap<u32, String>,
    pub thread_cswitch: HashMap<u32, u64>,
    pub report: CpuReport,
    pub t0_ns: u64,
}

/// Run the profiler and return the aggregated report plus the model samples.
pub fn profile(cfg: &Cfg) -> Result<(CpuReport, Vec<model::CpuSample>), String> {
    let mut c = backend_collect(cfg)?;
    attribute_waits(&mut c);
    let samples = to_model_samples(&c);
    aggregate(&mut c);
    Ok((c.report, samples))
}

/// A profiling run in the background: `start` → … → `stop()` returns results immediately.
pub struct Running {
    stop: StopHandle,
    handle: std::thread::JoinHandle<Result<(CpuReport, Vec<model::CpuSample>), String>>,
}

/// Start profiling on a background thread (spawn or attach); combine with `cfg.duration` as a budget.
pub fn start(mut cfg: Cfg) -> Running {
    let stop = cfg.stop.clone().unwrap_or_default();
    cfg.stop = Some(stop.clone());
    let handle = std::thread::Builder::new().name("fta-cpu-sampler".into()).spawn(move || profile(&cfg)).expect("spawn sampler thread");
    Running { stop, handle }
}

impl Running {
    /// Stop now and wait for the results.
    pub fn stop(self) -> Result<(CpuReport, Vec<model::CpuSample>), String> {
        self.stop.stop();
        self.handle.join().map_err(|_| "sampler thread panicked".to_string())?
    }
    /// Wait for the run to end by itself (duration / target exit / a `StopHandle::stop()` elsewhere).
    pub fn join(self) -> Result<(CpuReport, Vec<model::CpuSample>), String> {
        self.handle.join().map_err(|_| "sampler thread panicked".to_string())?
    }
    /// A handle another thread can use to stop this run.
    pub fn stop_handle(&self) -> StopHandle { self.stop.clone() }
    pub fn is_finished(&self) -> bool { self.handle.is_finished() }
}

/// fta-prof collector entry point: fills `sink.cpu` and appends CPU findings.
pub fn collect(cfg: &Cfg, sink: &mut model::Session) -> Result<CpuReport, String> {
    let (rep, samples) = profile(cfg)?;
    sink.cpu.extend(samples);
    sink.findings.extend(rep.findings());
    if sink.meta.start_ns == 0 {
        sink.meta.start_ns = sink.cpu.first().map(|s| s.ts_ns).unwrap_or(0);
    }
    Ok(rep)
}

#[cfg(windows)]
fn backend_collect(cfg: &Cfg) -> Result<Collected, String> {
    let admin = win::is_admin();
    match cfg.backend {
        BackendPref::UserMode => win::collect(cfg),
        BackendPref::Etw => etw::collect(cfg),
        BackendPref::Auto if !admin => win::collect(cfg),
        BackendPref::Auto => match etw::collect(cfg) {
            Ok(c) => Ok(c),
            // the ETW session could not start (e.g. too many system loggers): user-mode fallback
            Err(e) if e.starts_with(etw::START_ERR) => {
                let mut c = win::collect(cfg)?;
                c.report.notes.push(format!("ETW unavailable ({e}); used the user-mode sampler"));
                Ok(c)
            }
            Err(e) => Err(e),
        },
    }
}
#[cfg(target_os = "linux")]
fn backend_collect(cfg: &Cfg) -> Result<Collected, String> { linux::collect(cfg) }
#[cfg(not(any(windows, target_os = "linux")))]
fn backend_collect(_cfg: &Cfg) -> Result<Collected, String> { Err("unsupported OS".into()) }

/// During sampling `RawSample.wait` holds an `OsWait` hint; turn it into a `WaitReason`
/// using the (now symbolised) stack.
pub fn attribute_waits(c: &mut Collected) {
    let frames = &c.frames;
    c.ring.for_each_mut(|s, fr| {
        if s.state == ring::ST_WAITING {
            s.wait = classify::classify_wait(classify::OsWait::from_u8(s.wait), fr, frames) as u8;
        }
    });
}

pub fn to_model_samples(c: &Collected) -> Vec<model::CpuSample> {
    let mut out = Vec::with_capacity(c.ring.len());
    for s in c.ring.iter() {
        let state = match s.state {
            ring::ST_RUNNING => model::CpuState::Running,
            ring::ST_READY => model::CpuState::Ready,
            _ => model::CpuState::Waiting { reason: WaitReason::from_u8(s.wait).as_str().to_string() },
        };
        // model order: outermost first (root .. leaf)
        let stack = c.ring.frames(s).iter().rev().map(|&id| c.frames.to_model(id)).collect();
        out.push(model::CpuSample { ts_ns: s.ts_ns, thread: s.tid as u64, state, stack });
    }
    out
}

/// Compute folded stacks, per-thread breakdown and totals into `c.report`.
pub fn aggregate(c: &mut Collected) {
    let mut folded_cpu: HashMap<String, u64> = HashMap::new();
    let mut folded_wait: HashMap<String, u64> = HashMap::new();
    let mut hot: HashMap<String, u64> = HashMap::new();
    let mut hot_py: HashMap<String, u64> = HashMap::new();
    let mut threads: BTreeMap<u32, ThreadBreakdown> = BTreeMap::new();
    let r = &mut c.report;
    r.state_totals.clear();
    r.category_totals.clear();
    for s in c.ring.iter() {
        let t = threads.entry(s.tid).or_insert_with(|| ThreadBreakdown { tid: s.tid as u64, name: c.thread_names.get(&s.tid).cloned().unwrap_or_default(), ..Default::default() });
        t.samples += 1;
        let frames = c.ring.frames(s);
        let mut key = String::new();
        for &id in frames.iter().rev() {
            if !key.is_empty() { key.push(';'); }
            key.push_str(&c.frames.label(id));
        }
        if key.is_empty() { key.push_str("[unknown]"); }
        match s.state {
            ring::ST_RUNNING | ring::ST_READY => {
                if s.state == ring::ST_RUNNING { t.running += 1; *r.state_totals.entry("running".into()).or_default() += 1; } else { t.ready += 1; *r.state_totals.entry("ready".into()).or_default() += 1; }
                let cat = classify::sample_category(frames, &c.frames);
                *t.categories.entry(cat.as_str().into()).or_default() += 1;
                *r.category_totals.entry(cat.as_str().into()).or_default() += 1;
                *folded_cpu.entry(key).or_default() += 1;
                if let Some(&leaf) = frames.first() {
                    *hot.entry(c.frames.label(leaf)).or_default() += 1;
                }
                if let Some(&p) = frames.iter().find(|&&id| c.frames.info(id).lang == model::Lang::Python) {
                    let i = c.frames.info(p);
                    *hot_py.entry(format!("{} ({}:{})", i.func, i.file.as_deref().unwrap_or("?"), i.line.unwrap_or(0))).or_default() += 1;
                }
            }
            _ => {
                let reason = WaitReason::from_u8(s.wait).as_str();
                *t.waiting.entry(reason.into()).or_default() += 1;
                *r.state_totals.entry(format!("waiting:{reason}")).or_default() += 1;
                *folded_wait.entry(format!("[wait:{reason}];{key}")).or_default() += 1;
            }
        }
    }
    for (tid, t) in threads.iter_mut() {
        t.context_switches = *c.thread_cswitch.get(tid).unwrap_or(&0);
    }
    let sort = |m: HashMap<String, u64>| { let mut v: Vec<_> = m.into_iter().collect(); v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0))); v };
    r.folded_cpu = sort(folded_cpu);
    r.folded_wait = sort(folded_wait);
    let mut h = sort(hot);
    h.truncate(30);
    r.hot_functions = h;
    let mut hp = sort(hot_py);
    hp.truncate(30);
    r.hot_python_functions = hp;
    r.threads = threads.into_values().collect();
    r.samples = c.ring.len() as u64;
    r.dropped = c.ring.dropped();
}

/// Monotonic nanoseconds (QPC on Windows, CLOCK_MONOTONIC on Linux) — same clock domain as
/// CUPTI's default timestamps on each OS is NOT guaranteed; fta-prof aligns via `Meta.start_ns`.
pub fn now_ns() -> u64 {
    #[cfg(windows)]
    { win::qpc_ns() }
    #[cfg(target_os = "linux")]
    {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    { 0 }
}
