//! * CPython frames recovered out-of-process by reading interpreter memory (3.13/3.14 via `_Py_DebugOffsets`),
use fta_prof_model as model;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub mod classify;
pub mod hw;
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
#[cfg(target_os = "linux")]
pub mod linux_sched;

pub use classify::{Category, WaitReason};

#[derive(Debug, Clone)]
pub enum Target {
        Spawn(Vec<String>),
        Attach(u32),
}

#[derive(Debug, Clone)]
pub struct Cfg {
    pub target: Target,
        pub hz: u32,
        pub duration: Option<Duration>,
        pub max_samples: usize,
        pub max_frames: usize,
        pub python: bool,
        pub pmu: bool,
        pub env: Vec<(String, String)>,
        pub stop: Option<StopHandle>,
        pub backend: BackendPref,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendPref {
        #[default]
    Auto,
        UserMode,
        Etw,
}

#[derive(Debug, Clone, Default)]
pub struct StopHandle(Arc<AtomicBool>);

impl StopHandle {
    pub fn new() -> Self { Self::default() }
        pub fn stop(&self) { self.0.store(true, Ordering::Release); }
    pub fn is_stopped(&self) -> bool { self.0.load(Ordering::Acquire) }
}

impl Default for Cfg {
    fn default() -> Self {
        Cfg { target: Target::Attach(0), hz: 1000, duration: None, max_samples: 2_000_000, max_frames: 96, python: true, pmu: true, env: vec![], stop: None, backend: BackendPref::Auto }
    }
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct Backend {
    pub name: String,
    pub admin: bool,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct ThreadBreakdown {
    pub tid: u64,
    pub name: String,
    pub samples: u64,
    pub running: u64,
    pub ready: u64,
        pub waiting: BTreeMap<String, u64>,
        pub categories: BTreeMap<String, u64>,
    pub context_switches: u64,
        pub gil_held: u64,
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
        pub derived: BTreeMap<String, f64>,
        pub topdown: BTreeMap<String, f64>,
    pub topdown_reason: String,
        pub intel_pt: String,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct GilInfo {
    pub available: bool,
    pub reason: String,
        pub observed: u64,
        pub held: u64,
        pub held_running: u64,
        pub held_waiting: u64,
        pub holder_share: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct OffCpuInfo {
    pub available: bool,
    pub reason: String,
        pub runq_latency_us: Vec<(u64, u64)>,
    pub runq_events: u64,
    pub runq_mean_us: f64,
    pub runq_p50_us: f64,
    pub runq_p99_us: f64,
    pub runq_max_us: f64,
        pub wakers: Vec<(String, u64)>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct AllocInfo {
    pub available: bool,
    pub reason: String,
    pub mean_interval_bytes: u64,
    pub events: u64,
    pub bytes: u64,
    pub sampled: u64,
        pub folded: Vec<(String, u64)>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct NativeFrameRef {
    pub label: String,
    pub module_path: String,
    pub rva: u64,
}

#[derive(Debug, Clone, Default)]
pub struct WakerInfo {
        pub pid: u32,
    pub tid: u32,
        pub frames: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct PythonInfo {
    pub detected: bool,
    pub version: String,
    pub frames_recovered: bool,
    pub reason: String,
}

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
        pub sampler_ns_per_tick: f64,
    pub threads: Vec<ThreadBreakdown>,
        pub state_totals: BTreeMap<String, u64>,
        pub category_totals: BTreeMap<String, u64>,
        pub oversubscribed_ticks: u64,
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
    pub gil: GilInfo,
    pub offcpu: OffCpuInfo,
    pub alloc: AllocInfo,
                pub native_frames: Vec<NativeFrameRef>,
    pub folded_cpu: Vec<(String, u64)>,
        pub folded_wait: Vec<(String, u64)>,
        pub hot_functions: Vec<(String, u64)>,
        pub hot_python_functions: Vec<(String, u64)>,
    pub notes: Vec<String>,
}

impl CpuReport {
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

                        pub fn findings(&self) -> Vec<model::Finding> {
        let mut out = vec![];
        let total = self.samples.max(1) as f64;
        let wait = |r: &str| self.threads.iter().map(|t| *t.waiting.get(r).unwrap_or(&0)).sum::<u64>() as f64;
        let obs = self.runnable_observations.max(1) as f64;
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
            push("lock-contention", lock / total, top_wait_where(&self.folded_wait, "lock"), {
                let mut e = format!("{:.0} lock-wait samples / {:.0}", lock, total);
                if let Some((k, n)) = self.offcpu.wakers.iter().find(|w| w.0.starts_with("[wait:lock]")) {
                    e.push_str(&format!("; top waiter <- waker (who released the lock): {} ({n} samples)", k.trim_start_matches("[wait:lock];")));
                }
                e
            },
                &["spin-then-sleep-worker-wait", "per-thread-model-data-pool", "per-thread-duplicate-accumulator", "atomic-chunk-work-stealing", "dynamic-work-queue-threads"],
                conf(0.7), "shrink or split the critical section shown in `where`; give each thread its own data instead of a shared lock");
        }
        let gil = wait("gil");
        if gil / total > 0.05 {
            push("lock-contention", gil / total, "CPython GIL".into(), format!("{:.0} GIL-wait samples", gil),
                &["process-pool-episode-parallel", "block-idle-threads-on-queue", "batched-signal-thread", "compiled-hotspot-with-python-fallback"],
                conf(0.6), "move Python-heavy work to processes, or release the GIL in compiled code");
        }
        if self.gil.observed > 0 && self.gil.held_waiting as f64 / self.gil.observed as f64 > 0.05 {
            let who = self.gil.holder_share.iter().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|x| x.0.clone()).unwrap_or_default();
            push("gil-held-while-blocked", self.gil.held_waiting as f64 / total, who, format!("{}/{} Python-thread samples hold the GIL while blocked off-CPU", self.gil.held_waiting, self.gil.observed),
                &["offthread-native-call", "nogil-dynamic-part-scheduling", "process-pool-episode-parallel"],
                0.8, "release the GIL around blocking native calls (Py_BEGIN_ALLOW_THREADS / nogil) or move them off the Python thread");
        }
        if let Some(p99) = (self.offcpu.runq_events > 100).then_some(self.offcpu.runq_p99_us) {
            if p99 > 5_000.0 {
                push("run-queue-latency", (self.offcpu.runq_mean_us * self.offcpu.runq_events as f64 / 1e6 / (self.wall_ns.max(1) as f64 / 1e9)).min(1.0), format!("pid {}", self.pid),
                    format!("ready→running p50 {:.0} µs, p99 {:.0} µs, max {:.0} µs over {} wake-ups", self.offcpu.runq_p50_us, p99, self.offcpu.runq_max_us, self.offcpu.runq_events),
                    &["thread-oversubscription-guard", "thread-affinity-pinning", "numa-cpu-binding"], 0.85, "fewer runnable threads than cores, or pin latency-critical threads");
            }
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
        let parts: Vec<&str> = k.split(';').skip(1).filter(|f| !classify::is_system_module(f.split('!').next().unwrap_or(""))).collect();
        parts[parts.len().saturating_sub(3)..].join(";")
    }).unwrap_or_default()
}

pub struct Collected {
    pub ring: ring::SampleRing,
    pub frames: symbols::FrameTable,
    pub thread_names: HashMap<u32, String>,
    pub thread_cswitch: HashMap<u32, u64>,
    pub report: CpuReport,
    pub t0_ns: u64,
        pub wakers: Vec<WakerInfo>,
}

pub fn profile(cfg: &Cfg) -> Result<(CpuReport, Vec<model::CpuSample>), String> {
    let mut c = backend_collect(cfg)?;
    attribute_waits(&mut c);
    let samples = to_model_samples(&c);
    aggregate(&mut c);
    Ok((c.report, samples))
}

pub struct Running {
    stop: StopHandle,
    handle: std::thread::JoinHandle<Result<(CpuReport, Vec<model::CpuSample>), String>>,
}

pub fn start(mut cfg: Cfg) -> Running {
    let stop = cfg.stop.clone().unwrap_or_default();
    cfg.stop = Some(stop.clone());
    let handle = std::thread::Builder::new().name("fta-cpu-sampler".into()).spawn(move || profile(&cfg)).expect("spawn sampler thread");
    Running { stop, handle }
}

impl Running {
        pub fn stop(self) -> Result<(CpuReport, Vec<model::CpuSample>), String> {
        self.stop.stop();
        self.handle.join().map_err(|_| "sampler thread panicked".to_string())?
    }
        pub fn join(self) -> Result<(CpuReport, Vec<model::CpuSample>), String> {
        self.handle.join().map_err(|_| "sampler thread panicked".to_string())?
    }
        pub fn stop_handle(&self) -> StopHandle { self.stop.clone() }
    pub fn is_finished(&self) -> bool { self.handle.is_finished() }
}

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
        let stack = c.ring.frames(s).iter().rev().map(|&id| c.frames.to_model(id)).collect();
        out.push(model::CpuSample { ts_ns: s.ts_ns, thread: s.tid as u64, state, stack });
    }
    out
}

pub fn aggregate(c: &mut Collected) {
    let sort = |m: HashMap<String, u64>| { let mut v: Vec<_> = m.into_iter().collect(); v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0))); v };
    let mut folded_cpu: HashMap<String, u64> = HashMap::new();
    let mut folded_wait: HashMap<String, u64> = HashMap::new();
    let mut hot: HashMap<String, u64> = HashMap::new();
    let mut hot_py: HashMap<String, u64> = HashMap::new();
    let mut threads: BTreeMap<u32, ThreadBreakdown> = BTreeMap::new();
    let mut wakers: HashMap<String, u64> = HashMap::new();
    let (mut gil_obs, mut gil_held, mut gil_run, mut gil_wait) = (0u64, 0u64, 0u64, 0u64);
    let mut gil_obs_t: HashMap<u32, u64> = HashMap::new();
    let r = &mut c.report;
    r.state_totals.clear();
    r.category_totals.clear();
    for s in c.ring.iter() {
        let t = threads.entry(s.tid).or_insert_with(|| ThreadBreakdown { tid: s.tid as u64, name: c.thread_names.get(&s.tid).cloned().unwrap_or_default(), ..Default::default() });
        t.samples += 1;
        if s.gil != ring::GIL_UNKNOWN {
            gil_obs += 1;
            *gil_obs_t.entry(s.tid).or_default() += 1;
            if s.gil == ring::GIL_HELD {
                gil_held += 1;
                t.gil_held += 1;
                if s.state == ring::ST_WAITING { gil_wait += 1; } else { gil_run += 1; }
            }
        }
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
                if s.waker != ring::NO_WAKER {
                    if let Some(w) = c.wakers.get(s.waker as usize) {
                        let waiter = top_frames(frames, &c.frames, 3);
                        let wk = if reason == "sleep" { "[kernel: timer/DPC/I-O completion]".to_string() } else if w.pid != 0 && w.pid != r.pid { format!("[other process {}]", w.pid) } else if w.frames.is_empty() { if w.pid == 0 { "[kernel: timer/DPC/I-O completion]".into() } else { format!("[thread {} (no recent stack)]", w.tid) } } else { top_frames(&w.frames, &c.frames, 4) };
                        *wakers.entry(format!("[wait:{reason}];{waiter} <- {wk}")).or_default() += 1;
                    }
                }
                *folded_wait.entry(format!("[wait:{reason}];{key}")).or_default() += 1;
            }
        }
    }
    for (tid, t) in threads.iter_mut() {
        t.context_switches = *c.thread_cswitch.get(tid).unwrap_or(&0);
    }
    r.folded_cpu = sort(folded_cpu);
    r.folded_wait = sort(folded_wait);
    let mut h = sort(hot);
    h.truncate(30);
    r.hot_functions = h;
    let mut hp = sort(hot_py);
    hp.truncate(30);
    r.hot_python_functions = hp;
    if gil_obs > 0 {
        r.gil.available = true;
        r.gil.observed = gil_obs;
        r.gil.held = gil_held;
        r.gil.held_running = gil_run;
        r.gil.held_waiting = gil_wait;
        r.gil.holder_share = threads.values().filter(|t| t.gil_held > 0).map(|t| (if t.name.is_empty() { format!("tid {}", t.tid) } else { format!("{} ({})", t.name, t.tid) }, t.gil_held as f64 / gil_obs_t.get(&(t.tid as u32)).copied().unwrap_or(1).max(1) as f64)).collect();
    }
    if !wakers.is_empty() { r.offcpu.wakers = sort(wakers); r.offcpu.wakers.truncate(50); }
    r.native_frames = (0..c.frames.len() as u32).filter_map(|id| {
        let i = c.frames.info(id);
        Some(NativeFrameRef { label: c.frames.label(id), module_path: i.module_path.clone()?, rva: i.rva? })
    }).collect();
    r.threads = threads.into_values().collect();
    r.samples = c.ring.len() as u64;
    r.dropped = c.ring.dropped();
}

fn top_frames(leaf_first: &[u32], t: &symbols::FrameTable, n: usize) -> String {
    let v: Vec<&str> = leaf_first.iter().map(|&id| t.label_ref(id)).filter(|l| !classify::is_system_module(l.split('!').next().unwrap_or(""))).take(n).collect();
    if v.is_empty() { return leaf_first.first().map(|&id| t.label(id)).unwrap_or_else(|| "[unknown]".into()); }
    v.into_iter().rev().collect::<Vec<_>>().join(";")
}

/// Monotonic nanoseconds (QPC on Windows, CLOCK_MONOTONIC on Linux) — same clock domain as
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
