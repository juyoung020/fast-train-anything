//! `run` / `attach`: spawn (or attach to) the target, run collectors, stop at steady state or budget.
//!
//! Collectors:
//! - GPU trace: CUPTI Activity via the injection library (`CUDA_INJECTION64_PATH` -> fta_gpu_trace
//!   cdylib next to this exe). The injection writes a binary frame stream we tail live, which
//!   feeds steady-state detection.
//! - NVML device sampler (fta-nvml), CPU stack sampler (fta-cpu-prof, attached to the child pid).
//! - attach: CUPTI cannot attach to a process that did not load our injection at start, so
//!   `attach` collects CPU + NVML only (GPU trace only if the target was started under
//!   `fta-prof run`'s injection — then its trace file is reused via --trace-file).
use crate::analyze::Cfg as ACfg;
use crate::output::{Bundle, RunInfo};
use crate::steady::{self, Budget, LiveSteps, SteadyCfg, Stop};
use fta_prof_model::Session;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct Opts {
    pub cmd: Vec<String>,
    pub mode: String,
    pub kernel: Option<String>,
    pub top_k: usize,
    pub deep_budget_s: f64,
    pub contract: Option<PathBuf>,
    pub out: PathBuf,
    pub budget_s: f64,
    pub steady: bool,
    pub steady_cfg: SteadyCfg,
    pub cpu_hz: u32,
    pub no_gpu: bool,
}

pub fn default_out() -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    PathBuf::from(".fta-prof").join(format!("run-{t}"))
}

/// Locate the injection library next to the executable (or FTA_PROF_INJECTION).
pub fn injection_lib() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("FTA_PROF_INJECTION") { return Some(PathBuf::from(p)); }
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let names: &[&str] = if cfg!(windows) { &["fta_gpu_trace.dll"] } else { &["libfta_gpu_trace.so"] };
    for d in [dir.to_path_buf(), dir.join(".."), dir.join("deps")] {
        for n in names { if d.join(n).exists() { return Some(d.join(n)); } }
    }
    None
}

/// Live GPU-trace tail + step tracking.
struct LiveGpu {
    path: PathBuf,
    tail: Option<fta_gpu_trace::format::Tail>,
    steps: LiveSteps,
    seen: usize,
    open_markers: std::collections::HashMap<u64, (String, u64)>,
}
impl LiveGpu {
    fn poll(&mut self) {
        if self.tail.is_none() && self.path.exists() { self.tail = fta_gpu_trace::format::Tail::open(&self.path).ok(); }
        let Some(t) = self.tail.as_mut() else { return };
        if t.poll().is_err() { return; }
        let d = &t.dec.out;
        for r in &d.recs[self.seen..] {
            if r.kind == fta_gpu_trace::format::kind::KERNEL { self.steps.push_kernel(d.str(r.name), r.start); }
            else if r.kind == fta_gpu_trace::format::kind::MARKER {
                // NVTX start (sub & 2) and end (sub & 4) arrive as separate records keyed by marker id (x)
                if r.end > r.start { self.steps.push_nvtx(d.str(r.name), r.start, r.end); }
                else if r.sub & 2 != 0 { self.open_markers.insert(r.x, (d.str(r.name).to_string(), r.start)); }
                else if r.sub & 4 != 0 { if let Some((n, s0)) = self.open_markers.remove(&r.x) { self.steps.push_nvtx(&n, s0, r.start); } }
            }
        }
        self.seen = d.recs.len();
    }
}

fn spawn(cmd: &[String], env: &[(String, String)], log: &Path) -> Result<Child, String> {
    let f = std::fs::File::create(log).map_err(|e| e.to_string())?;
    let f2 = f.try_clone().map_err(|e| e.to_string())?;
    let mut c = Command::new(&cmd[0]);
    c.args(&cmd[1..]).stdin(Stdio::null()).stdout(f).stderr(f2);
    for (k, v) in env { c.env(k, v); }
    c.spawn().map_err(|e| format!("spawn {}: {e}", cmd[0]))
}

/// Wait for exit / steady state / budget; returns why we stopped.
fn supervise(child: &mut Child, budget: &Budget, live: &mut Option<LiveGpu>, o: &Opts) -> Stop {
    loop {
        if let Ok(Some(_)) = child.try_wait() { return Stop::Exited; }
        if budget.expired() { return Stop::Budget; }
        if let Some(l) = live.as_mut() {
            l.poll();
            if o.steady {
                let st = l.steps.steps();
                if let s @ Stop::Steady { .. } = steady::steady(&st, &o.steady_cfg) { return s; }
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Ask the injection to flush (control file), wait until the trace file stops growing, then kill.
fn stop_child(child: &mut Child, ctl: Option<&Path>, trace: &Path, grace: Duration) -> Option<i32> {
    if let Ok(Some(s)) = child.try_wait() { return s.code(); }
    if let Some(p) = ctl { let _ = fta_gpu_trace::control::send(p, "flush"); }
    let t = Instant::now();
    let mut last = (u64::MAX, Instant::now());
    while t.elapsed() < grace {
        if let Ok(Some(s)) = child.try_wait() { return s.code(); }
        let len = std::fs::metadata(trace).map(|m| m.len()).unwrap_or(0);
        if len != last.0 { last = (len, Instant::now()); } else if last.1.elapsed() > Duration::from_millis(300) { break; }
        std::thread::sleep(Duration::from_millis(20));
    }
    let _ = child.kill();
    child.wait().ok().and_then(|s| s.code())
}

fn cpu_thread(pid: u32, hz: u32, secs: f64) -> std::thread::JoinHandle<Result<(fta_cpu_prof::CpuReport, Vec<fta_prof_model::CpuSample>), String>> {
    std::thread::spawn(move || {
        let cfg = fta_cpu_prof::Cfg { target: fta_cpu_prof::Target::Attach(pid), hz, duration: Some(Duration::from_secs_f64(secs)), ..Default::default() };
        fta_cpu_prof::profile(&cfg)
    })
}

fn nvml_start(info: &mut RunInfo) -> Option<fta_nvml::Sampler> {
    match fta_nvml::Sampler::start(fta_nvml::Cfg::default()) {
        Ok(s) => { info.collectors.push("nvml".into()); Some(s) }
        Err(e) => { info.notes.push(format!("nvml unavailable: {e}")); None }
    }
}

fn merge_cpu(s: &mut Session, info: &mut RunInfo, r: Option<std::thread::Result<Result<(fta_cpu_prof::CpuReport, Vec<fta_prof_model::CpuSample>), String>>>) {
    match r {
        Some(Ok(Ok((rep, samples)))) => {
            info.collectors.push(format!("cpu ({} samples)", samples.len()));
            s.cpu.extend(samples);
            s.findings.extend(rep.findings());
            if s.meta.start_ns == 0 { s.meta.start_ns = s.cpu.first().map(|c| c.ts_ns).unwrap_or(0); }
        }
        Some(Ok(Err(e))) => info.notes.push(format!("cpu sampler: {e}")),
        _ => info.notes.push("cpu sampler thread failed".into()),
    }
}

/// One measured execution of the target. `deep` = env for the metrics phase.
fn one_pass(o: &Opts, budget_s: f64, extra_env: &[(String, String)], info: &mut RunInfo) -> Result<(Session, Stop, Option<i32>), String> {
    std::fs::create_dir_all(&o.out).map_err(|e| e.to_string())?;
    // keep part of the budget for stop/flush, decode, analysis and writing the outputs
    let reserve = (budget_s * 0.15).clamp(0.5, 8.0);
    let budget = Budget::new((budget_s - reserve).max(budget_s * 0.5));
    let mut env: Vec<(String, String)> = extra_env.to_vec();
    let trace_file = o.out.join("gpu.fgt");
    let stop_file = o.out.join("gpu.ctl");
    let _ = std::fs::remove_file(&trace_file);
    let _ = std::fs::remove_file(&stop_file);
    let mut live = None;
    if !o.no_gpu {
        match injection_lib() {
            Some(lib) => {
                env.push(("CUDA_INJECTION64_PATH".into(), lib.display().to_string()));
                env.extend(fta_gpu_trace_env(&trace_file, &stop_file));
                live = Some(LiveGpu { path: trace_file.clone(), tail: None, steps: LiveSteps::default(), seen: 0, open_markers: Default::default() });
            }
            None => info.notes.push("GPU trace injection library not found (build fta-gpu-trace); GPU timeline not collected".into()),
        }
    }
    let mut s = Session::default();
    s.meta.cmd = o.cmd.clone();
    s.meta.host = std::env::var("COMPUTERNAME").or_else(|_| std::env::var("HOSTNAME")).unwrap_or_default();
    let nv = if o.no_gpu { None } else { nvml_start(info) };
    let mut child = spawn(&o.cmd, &env, &o.out.join("target.log"))?;
    let cpu = cpu_thread(child.id(), o.cpu_hz, budget.remaining().as_secs_f64());
    let stop = supervise(&mut child, &budget, &mut live, o);
    let code = stop_child(&mut child, live.as_ref().map(|_| stop_file.as_path()), &trace_file, Duration::from_secs(3));
    merge_cpu(&mut s, info, cpu.join().ok().map(Ok));
    if let Some(n) = nv { n.finish_into(&mut s); }
    if live.is_some() && trace_file.exists() {
        match fta_gpu_trace::format::read_file(&trace_file) {
            Ok(d) => {
                info.collectors.push(format!("cupti-trace ({} records)", d.recs.len()));
                fta_gpu_trace::convert::into_session(&d, &mut s);
            }
            Err(e) => info.notes.push(format!("gpu trace decode: {e}")),
        }
    }
    Ok((s, stop, code))
}

/// Env understood by the injection library (output stream + control file).
fn fta_gpu_trace_env(trace: &Path, ctl: &Path) -> Vec<(String, String)> {
    vec![("FTA_TRACE_OUT".into(), trace.display().to_string()), ("FTA_TRACE_CTL".into(), ctl.display().to_string())]
}

pub fn run(o: &Opts) -> Result<Bundle, String> {
    if o.cmd.is_empty() { return Err("no command given (use: fta-prof run -- <cmd...>)".into()); }
    let t0 = Instant::now();
    let mut info = RunInfo { mode: o.mode.clone(), budget_s: o.budget_s, ..Default::default() };
    let deep = o.mode == "deep";
    // deep: the trace pass gets most of the budget, then a short replay pass on top-K kernels
    let trace_budget = if deep { (o.budget_s - o.deep_budget_s).max(o.budget_s * 0.5) } else { o.budget_s };
    let (mut s, stop, code) = one_pass(o, trace_budget, &[], &mut info)?;
    info.stop = stop.label();
    info.exit_code = code;
    if deep {
        let picks = pick_deep_kernels(&s, o.kernel.as_deref(), o.top_k);
        let left = (o.budget_s - t0.elapsed().as_secs_f64()).min(o.deep_budget_s);
        if picks.is_empty() { info.notes.push("deep: no kernels to replay".into()); }
        else if left < 2.0 { info.notes.push("deep: budget exhausted before replay pass".into()); }
        else {
            let re = picks.iter().map(|n| regex::escape(n)).collect::<Vec<_>>().join("|");
            let env = vec![("FTA_GPU_METRICS_KERNELS".into(), re), ("FTA_GPU_METRICS_SET".into(), DEEP_METRICS.join(",")), ("FTA_GPU_METRICS_BUDGET_S".into(), format!("{left:.1}"))];
            let mut o2 = o.clone();
            o2.out = o.out.join("deep");
            o2.steady = true;
            let (s2, st2, _) = one_pass(&o2, left, &env, &mut info)?;
            info.notes.push(format!("deep pass on {} kernels: {}", picks.len(), st2.label()));
            for k2 in s2.kernels.into_iter().filter(|k| !k.metrics.is_empty() || !k.stall.is_empty()) {
                match s.kernels.iter_mut().find(|k| k.name == k2.name) {
                    Some(k) => { k.metrics.extend(k2.metrics); k.stall.extend(k2.stall); }
                    None => s.kernels.push(fta_prof_model::KernelStat { calls: 0, total_ns: 0, ..k2 }),
                }
            }
        }
    }
    info.wall_s = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    finish(s, o.contract.as_deref(), info)
}

/// Minimal counter set needed by the finding rules (occupancy, bank conflicts, coalescing, SOL, waves).
pub const DEEP_METRICS: &[&str] = &[
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "launch__waves_per_multiprocessor",
];

pub fn pick_deep_kernels(s: &Session, re: Option<&str>, k: usize) -> Vec<String> {
    let re = re.and_then(|r| regex::Regex::new(r).ok());
    s.kernel_totals().into_iter().filter(|x| re.as_ref().is_none_or(|r| r.is_match(&x.name))).take(k.max(1)).map(|x| x.name).collect()
}

fn launch_record(pid: u32) -> PathBuf { PathBuf::from(".fta-prof").join("launch").join(format!("{pid}.json")) }

/// Start a long-running target with the injection loaded but dormant (~zero overhead) so that
/// `attach --pid` can switch the CUPTI trace on for a window later. Returns the pid.
pub fn launch(cmd: &[String], out: &Path) -> Result<u32, String> {
    if cmd.is_empty() { return Err("launch -- <cmd...>".into()); }
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let lib = injection_lib().ok_or("GPU trace injection library not found (build fta-gpu-trace)")?;
    let (trace, ctl) = (std::fs::canonicalize(out).unwrap_or(out.to_path_buf()).join("gpu.fgt"), std::fs::canonicalize(out).unwrap_or(out.to_path_buf()).join("gpu.ctl"));
    let mut env = vec![("CUDA_INJECTION64_PATH".to_string(), lib.display().to_string()), ("FTA_TRACE_MODE".into(), "dormant".into())];
    env.extend(fta_gpu_trace_env(&trace, &ctl));
    let child = spawn(cmd, &env, &out.join("target.log"))?;
    let pid = child.id();
    let rec = launch_record(pid);
    std::fs::create_dir_all(rec.parent().unwrap()).map_err(|e| e.to_string())?;
    std::fs::write(&rec, serde_json::json!({"pid": pid, "trace": trace, "ctl": ctl, "cmd": cmd}).to_string()).map_err(|e| e.to_string())?;
    std::mem::forget(child); // keeps running after we exit
    Ok(pid)
}

/// Profile a running process for `secs`. CUPTI cannot attach to a process that did not load our
/// injection at start: a process started with `fta-prof launch` gets its dormant trace switched on
/// for the window; any other process gets CPU sampling + NVML only.
pub fn attach(pid: u32, secs: f64, out: &Path, contract: Option<&Path>, hz: u32) -> Result<Bundle, String> {
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let mut info = RunInfo { mode: "attach".into(), budget_s: secs, ..Default::default() };
    let rec: Option<serde_json::Value> = std::fs::read(launch_record(pid)).ok().and_then(|b| serde_json::from_slice(&b).ok());
    let gpu = rec.as_ref().and_then(|r| Some((PathBuf::from(r["trace"].as_str()?), PathBuf::from(r["ctl"].as_str()?))));
    if gpu.is_none() { info.notes.push("attach: process was not started with `fta-prof launch`, so no CUPTI trace (CUPTI cannot attach later); CPU + NVML only".into()); }
    let mut s = Session::default();
    s.meta.cmd = rec.as_ref().and_then(|r| serde_json::from_value(r["cmd"].clone()).ok()).unwrap_or_else(|| vec![format!("pid:{pid}")]);
    if let Some((_, ctl)) = &gpu { fta_gpu_trace::control::send(ctl, &format!("on {secs}")).map_err(|e| e.to_string())?; }
    let nv = nvml_start(&mut info);
    let cpu = cpu_thread(pid, hz, secs);
    merge_cpu(&mut s, &mut info, cpu.join().ok().map(Ok));
    if let Some(n) = nv { n.finish_into(&mut s); }
    if let Some((trace, ctl)) = &gpu {
        let _ = fta_gpu_trace::control::send(ctl, "off");
        std::thread::sleep(Duration::from_millis(100));
        let _ = fta_gpu_trace::control::send(ctl, "flush");
        std::thread::sleep(Duration::from_millis(600));
        let lo = s.cpu.iter().map(|c| c.ts_ns).min().unwrap_or(0);
        match fta_gpu_trace::format::read_file(trace) {
            Ok(d) => {
                let mut g = Session::default();
                fta_gpu_trace::convert::into_session(&d, &mut g);
                g.gpu.retain(|e| e.end_ns >= lo);
                info.collectors.push(format!("cupti-trace ({} events in window)", g.gpu.len()));
                s.gpu = g.gpu;
                if s.meta.overhead_pct.is_none() { s.meta.overhead_pct = g.meta.overhead_pct; }
            }
            Err(e) => info.notes.push(format!("trace file: {e}")),
        }
    }
    info.stop = "attach window ended".into();
    info.wall_s = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    finish(s, contract, info)
}

pub fn finish(s: Session, contract: Option<&Path>, mut info: RunInfo) -> Result<Bundle, String> {
    let c = match contract { Some(p) => Some(crate::contract::Contract::load(p)?), None => None };
    let cfg = ACfg::for_gpu(&s.meta.gpu_name);
    if s.meta.overhead_pct.is_none() { info.notes.push("profiler overhead: not reported by collectors".into()); }
    Ok(crate::finalize(s, &cfg, c.as_ref(), info))
}
