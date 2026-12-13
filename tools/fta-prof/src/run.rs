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
        pub steps_file: Option<PathBuf>,
        pub hold_until: Option<PathBuf>,
    pub hold_budget_s: f64,
        pub env_per_step: Option<u64>,
    pub skip_launches: u32,
    pub hot_pcs: usize,
    pub hot_lines: usize,
}

pub fn default_out() -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    PathBuf::from(".fta-prof").join(format!("run-{t}"))
}

pub fn injection_lib() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("FTA_PROF_INJECTION") { return Some(PathBuf::from(p)).filter(|p| p.exists()); }
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let names: &[&str] = if cfg!(windows) { &["fta_gpu_trace.dll"] } else { &["libfta_gpu_trace.so"] };
    for d in [dir.to_path_buf(), dir.join(".."), dir.join("deps")] {
        for n in names { if d.join(n).exists() { return Some(d.join(n)); } }
    }
    None
}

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

fn supervise(child: &mut Child, budget_s: f64, live: &mut Option<LiveGpu>, o: &Opts, info: &mut RunInfo) -> Stop {
    let mut sf = o.steps_file.as_deref().map(crate::measure::StepsFile::new);
    if let Some(h) = &o.hold_until {
        let (secs, alive, note) = crate::measure::hold(h, o.hold_budget_s, || !matches!(child.try_wait(), Ok(Some(_))), || { if let Some(l) = live.as_mut() { l.poll(); } });
        info.hold_s = (secs * 100.0).round() / 100.0;
        info.notes.extend(note);
        if !alive { return Stop::Exited; }
    }
    if let Some(f) = sf.as_mut() { f.begin_measure(); }
    let skip = live.as_mut().map(|l| { l.poll(); l.steps.steps().len() }).unwrap_or(0);
    let budget = Budget::new(budget_s);
    let st = steady::supervise_loop(&budget, o.steady, &o.steady_cfg, Duration::from_millis(50), || !matches!(child.try_wait(), Ok(Some(_))),
        || match sf.as_mut() {
            Some(f) => { f.poll(); Some(f.steps_ns()) }
            None => live.as_mut().map(|l| { l.poll(); l.steps.steps().get(skip..).map(<[u64]>::to_vec).unwrap_or_default() }),
        });
    if let Some(f) = sf.as_mut() {
        f.poll();
        let v = f.steps_ns();
        info.measured_steps = v.len();
        let m = crate::measure::median_ns(&v, o.steady_cfg.warmup);
        if m > 0 { info.steps_per_s = 1e9 / m as f64; info.steps_source = "steps-file".into(); }
        else { info.notes.push(format!("steps file {}: no measured steps", f_path(o))); }
    }
    st
}
fn f_path(o: &Opts) -> String { o.steps_file.as_ref().map(|p| p.display().to_string()).unwrap_or_default() }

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

fn cpu_thread_stop(pid: u32, hz: u32, secs: f64, stop: Option<fta_cpu_prof::StopHandle>) -> std::thread::JoinHandle<Result<(fta_cpu_prof::CpuReport, Vec<fta_prof_model::CpuSample>), String>> {
    std::thread::spawn(move || {
        let cfg = fta_cpu_prof::Cfg { target: fta_cpu_prof::Target::Attach(pid), hz, duration: Some(Duration::from_secs_f64(secs)), stop, ..Default::default() };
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

fn one_pass(o: &Opts, budget_s: f64, extra_env: &[(String, String)], counters: bool, info: &mut RunInfo) -> Result<(Session, Stop, Option<i32>), String> {
    std::fs::create_dir_all(&o.out).map_err(|e| e.to_string())?;
    let reserve = (budget_s * 0.15).clamp(0.5, 8.0);
    let measure_s = (budget_s - reserve).max(budget_s * 0.5);
    let hold_s = if o.hold_until.is_some() { o.hold_budget_s.max(0.0) } else { 0.0 };
    let mut env: Vec<(String, String)> = extra_env.to_vec();
    let trace_file = o.out.join("gpu.fgt");
    let stop_file = o.out.join("gpu.ctl");
    let _ = std::fs::remove_file(&trace_file);
    let _ = std::fs::remove_file(&stop_file);
    let out_abs = std::path::absolute(&o.out).unwrap_or(o.out.clone());
    let (zone_file, region_file) = (out_abs.join("zones.fzn"), out_abs.join("regions.frg"));
    let _ = std::fs::remove_file(&zone_file);
    let _ = std::fs::remove_file(&region_file);
    env.push(("FTA_ZONE_OUT".into(), zone_file.display().to_string()));
    env.push(("FTA_REGION_OUT".into(), region_file.display().to_string()));
    let mut live = None;
    let pm_file = out_abs.join("pm.json");
    if !o.no_gpu {
        match injection_lib() {
            Some(lib) => {
                env.push(("CUDA_INJECTION64_PATH".into(), lib.display().to_string()));
                env.extend(fta_gpu_trace_env(&trace_file, &stop_file));
                let m = if counters { metrics_injection_lib() } else { None };
                if m.is_none() && counters { info.notes.push(format!("pm sampling off: {METRICS_HOW}")); }
                if let Some(m) = m {
                    let _ = std::fs::remove_file(&pm_file);
                    let _ = std::fs::remove_file(pm_file.with_extension("stop"));
                    env.push(("FTA_CHAIN_INJECTION".into(), m.display().to_string()));
                    env.push(("FTA_GPU_METRICS_PM_OUT".into(), pm_file.display().to_string()));
                    env.push(("FTA_GPU_METRICS_PM_S".into(), format!("{:.2}", (hold_s + measure_s - 1.0).max(0.5))));
                }
                live = Some(LiveGpu { path: trace_file.clone(), tail: None, steps: LiveSteps::default(), seen: 0, open_markers: Default::default() });
            }
            None => info.notes.push("GPU trace injection library not built: run `cargo build --release -p fta-gpu-trace` (tools/) or set FTA_PROF_INJECTION; GPU timeline not collected".into()),
        }
    }
    let mut s = Session::default();
    s.meta.cmd = o.cmd.clone();
    s.meta.host = std::env::var("COMPUTERNAME").or_else(|_| std::env::var("HOSTNAME")).unwrap_or_default();
    (s.meta.rank, s.meta.world_size) = crate::instr::rank_from_env();
    let nv = if o.no_gpu { None } else { nvml_start(info) };
    let mut child = spawn(&o.cmd, &env, &o.out.join("target.log"))?;
    let target_pid = child.id();
    let stop_h = fta_cpu_prof::StopHandle::new();
    let cpu = cpu_thread_stop(target_pid, o.cpu_hz, hold_s + measure_s, Some(stop_h.clone()));
    let stop = supervise(&mut child, measure_s, &mut live, o, info);
    stop_h.stop();
    pm_stop(&pm_file, &mut child);
    let code = stop_child(&mut child, live.as_ref().map(|_| stop_file.as_path()), &trace_file, Duration::from_secs(3));
    merge_cpu(&mut s, info, cpu.join().ok().map(Ok));
    if let Some(n) = nv { let c = n.finish_into(&mut s); info.gpu_other_processes = crate::measure::other_gpu_processes(&c.processes, target_pid); }
    if live.is_some() && trace_file.exists() {
        match fta_gpu_trace::format::read_file(&trace_file) {
            Ok(d) => {
                info.collectors.push(format!("cupti-trace ({} records)", d.recs.len()));
                fta_gpu_trace::convert::into_session(&d, &mut s);
            }
            Err(e) => info.notes.push(format!("gpu trace decode: {e}")),
        }
    }
    crate::instr::merge(&mut s, &zone_file, &region_file, info);
    pm_summary(&pm_file, info);
    Ok((s, stop, code))
}

fn fta_gpu_trace_env(trace: &Path, ctl: &Path) -> Vec<(String, String)> {
    vec![("FTA_TRACE_OUT".into(), trace.display().to_string()), ("FTA_TRACE_CTL".into(), ctl.display().to_string())]
}

pub fn run(o: &Opts) -> Result<Bundle, String> {
    if o.cmd.is_empty() { return Err("no command given (use: fta-prof run -- <cmd...>)".into()); }
    let t0 = Instant::now();
    let mut info = RunInfo { mode: o.mode.clone(), budget_s: o.budget_s, ..Default::default() };
    let deep = o.mode == "deep";
    let mut lock = None;
    if !o.no_gpu {
        let wait = Duration::from_secs_f64((o.budget_s * 0.1).clamp(0.0, 10.0));
        match crate::safety::CounterLock::acquire_within(wait) {
            Ok(l) => lock = Some(l),
            Err(e) => info.notes.push(crate::safety::skipped_note("pm-sampling", &e)),
        }
    }
    let trace_budget = if deep { (o.budget_s - o.deep_budget_s).max(o.budget_s * 0.5) } else { o.budget_s };
    let (mut s, stop, code) = one_pass(o, trace_budget, &[], lock.is_some(), &mut info)?;
    info.stop = stop.label();
    info.exit_code = code;
    if deep {
        let picks = pick_deep_kernels(&s, o.kernel.as_deref(), o.top_k);
        let (picks, refused) = crate::safety::tdr_safe_kernels(&picks, &crate::safety::max_launch_ns(&s), crate::safety::tdr_delay_s());
        info.notes.extend(refused.into_iter().map(|r| format!("deep: {r}")));
        let left = (o.budget_s + info.hold_s - t0.elapsed().as_secs_f64()).min(o.deep_budget_s);
        if picks.is_empty() { info.notes.push("deep: no kernels to replay".into()); }
        else if left < 2.0 { info.notes.push("deep: budget exhausted before replay pass".into()); }
        else if lock.is_none() && { 
            let wait = Duration::from_secs_f64((left * 0.5).min(left - 2.0).max(0.0));
            match crate::safety::CounterLock::acquire_within(wait) {
                Ok(l) => { lock = Some(l); false }
                Err(e) => { info.notes.push(crate::safety::skipped_note("range-profiler/kernel-replay, pc-sampling, sass-instrumentation", &e)); true }
            }
        } {}
        else {
            let left = (o.budget_s + info.hold_s - t0.elapsed().as_secs_f64()).min(o.deep_budget_s);
            match deep_pass(o, &picks, left) {
                Ok(mut d) => {
                    info.collectors.push(format!("deep ({} kernels, {} replay passes, range {:.0} ms, sass {:.0} ms, pc {:.0} ms / {} samples, {:.1} s wall)",
                        picks.len(), d.passes, d.range_ms, d.out.sass_ms, d.pc_ms, d.pc_samples, d.wall_s));
                    let hot = std::mem::take(&mut d.out.hot);
                    let lines = std::mem::take(&mut d.out.hot_lines);
                    let stage = std::mem::take(&mut d.out.stage_share);
                    info.notes.extend(d.out.errors.iter().map(|e| format!("deep: {e}")));
                    for k2 in d.out.kernels.into_iter().filter(|k| !k.metrics.is_empty() || !k.stall.is_empty()) {
                        match s.kernels.iter_mut().find(|k| k.name == k2.name) {
                            Some(k) => { k.metrics.extend(k2.metrics); if !k2.stall.is_empty() { k.stall = k2.stall; } if k.sol.is_none() { k.sol = k2.sol; } }
                            None => s.kernels.push(fta_prof_model::KernelStat { calls: 0, total_ns: 0, ..k2 }),
                        }
                    }
                    hot_findings(&mut s, &hot);
                    hot_line_findings(&mut s, &lines);
                    stage_share_findings(&mut s, &stage);
                }
                Err(e) => info.notes.push(format!("deep: {e}")),
            }
            deep_static(o, &picks, &mut s, &mut info);
        }
    }
    drop(lock);
    let may_probe = !o.no_gpu && o.budget_s + info.hold_s - t0.elapsed().as_secs_f64() > 4.0;
    attach_ceilings(&mut s, &mut info, may_probe);
    info.wall_s = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    info.env_per_step = o.env_per_step;
    let mut b = finish(s, o.contract.as_deref(), info)?;
    settle(&mut b, &o.steady_cfg);
    Ok(b)
}

pub fn settle(b: &mut Bundle, c: &SteadyCfg) {
    let a = &b.analysis.steps;
    if b.run.steps_per_s <= 0.0 && a.median_ns > 0 {
        b.run.steps_per_s = 1e9 / a.median_ns as f64;
        b.run.measured_steps = a.count;
        b.run.steps_source = a.source.clone();
    }
    b.run.steps_per_s = (b.run.steps_per_s * 1000.0).round() / 1000.0;
    b.run.confidence = crate::measure::confidence(&b.run.stop, b.run.measured_steps, c.warmup + c.window, crate::measure::has_other_compute(&b.run.gpu_other_processes));
}

fn pm_stop(pm_file: &Path, child: &mut Child) {
    let stop = pm_file.with_extension("stop");
    if std::fs::write(&stop, b"stop").is_err() { return; }
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(1) {
        if let Ok(Some(_)) = child.try_wait() { break; }
        let done = std::fs::read(pm_file).ok().and_then(|b| serde_json::from_slice::<fta_gpu_metrics::pmrun::PmOut>(&b).ok()).is_some_and(|p| p.done || p.error.is_some());
        if done { break; }
        std::thread::sleep(Duration::from_millis(20));
    }
    let _ = std::fs::remove_file(&stop);
}

fn pm_summary(pm_file: &Path, info: &mut RunInfo) {
    let Ok(b) = std::fs::read(pm_file) else { return };
    let Ok(p) = serde_json::from_slice::<fta_gpu_metrics::pmrun::PmOut>(&b) else { return };
    if let Some(e) = &p.error { info.notes.push(format!("pm sampling: {e}")); return; }
    let short = |m: &str| m.split('.').next().unwrap_or(m).trim_start_matches("smsp__").trim_start_matches("gr__").to_string();
    let stats: Vec<String> = p.metrics.iter().zip(&p.values).filter(|(m, _)| m.contains("pct")).map(|(m, v)| {
        let mx = v.iter().cloned().fold(0.0, f64::max);
        format!("{} max {mx:.0}% mean {:.0}%", short(m), v.iter().sum::<f64>() / v.len().max(1) as f64)
    }).collect();
    info.collectors.push(format!("pm-sampling ({} samples @ {:.0} us{}; {})", p.start_ns.len(), p.interval_us, if p.overflow { ", overflow" } else { "" }, stats.join(", ")));
}

fn attach_ceilings(s: &mut Session, info: &mut RunInfo, may_probe: bool) {
    if s.meta.gpu_name.is_empty() || !s.meta.ceilings.is_empty() { return; }
    let c = match crate::roofline::Ceilings::cached(&s.meta.gpu_name) {
        Some(c) => Some(c),
        None if may_probe => match crate::roofline::ensure(false) {
            Ok(c) => { info.notes.push(format!("roofline ceilings measured once for this GPU in {:.0} ms (cached)", c.probe_ms)); Some(c) }
            Err(e) => { info.notes.push(format!("roofline ceiling probe failed: {e}")); None }
        },
        None => None,
    };
    if let Some(c) = c.filter(|c| c.gpu == s.meta.gpu_name) { s.meta.ceilings = c.to_meta(); }
}

pub const DEEP_METRICS: &[&str] = fta_gpu_metrics::sets::DEEP;

pub const METRICS_HOW: &str = "metrics injection library not built: run `cargo build --release -p fta-gpu-metrics-inject` (tools/) or set FTA_PROF_METRICS_INJECTION";

pub fn metrics_injection_lib() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("FTA_PROF_METRICS_INJECTION") { return Some(PathBuf::from(p)).filter(|p| p.exists()); }
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let n = if cfg!(windows) { "fta_gpu_metrics_inject.dll" } else { "libfta_gpu_metrics_inject.so" };
    [dir.to_path_buf(), dir.join(".."), dir.join("deps")].into_iter().map(|d| d.join(n)).find(|p| p.exists())
}

fn deep_static(o: &Opts, picks: &[String], s: &mut Session, info: &mut RunInfo) {
    let t = Instant::now();
    let opt = fta_gpu_static::Options { sass: true, target_sm: (s.meta.sm.0 > 0).then(|| s.meta.sm.0 * 10 + s.meta.sm.1), ..Default::default() };
    let Ok(rep) = fta_gpu_static::analyze_path(Path::new(&o.cmd[0]), &opt) else { return };
    let sm = (s.meta.sm.0 > 0).then(|| s.meta.sm.0 * 10 + s.meta.sm.1);
    let mut n = 0;
    for (name, ks) in rep.kernels_for(sm) {
        let dn = fta_prof_model::demangle::demangle(&name);
        if !picks.iter().any(|p| *p == dn || *p == name) { continue; }
        if let Some(k) = s.kernels.iter_mut().find(|k| k.name == dn || k.name == name) {
            if k.static_info.is_none() { k.static_info = Some(ks.to_model()); n += 1; }
        }
    }
    if n > 0 { info.collectors.push(format!("static ({n} kernels, {:.0} ms)", t.elapsed().as_secs_f64() * 1e3)); }
}

fn hot_findings(s: &mut Session, hot: &[fta_gpu_metrics::deep::HotPc]) {
    let mut dis: std::collections::HashMap<String, std::collections::HashMap<(String, u64), String>> = Default::default();
    let gpu_ns: f64 = s.kernels.iter().map(|k| k.total_ns as f64).sum::<f64>().max(1.0);
    for h in hot {
        let sass = h.cubin.as_ref().and_then(|c| {
            let m = dis.entry(c.clone()).or_insert_with(|| disassemble(Path::new(c)));
            m.get(&(h.function.clone(), h.pc_offset)).cloned()
        });
        let share = s.kernels.iter().find(|k| k.name == h.kernel).map(|k| k.total_ns as f64 / gpu_ns).unwrap_or(0.0);
        let mut st: Vec<_> = h.stall.iter().collect();
        st.sort_by(|a, b| b.1.cmp(a.1));
        let tot: u32 = h.stall.values().sum::<u32>().max(1);
        let stalls = st.iter().take(3).map(|(r, n)| format!("{r} {:.0}%", 100.0 * **n as f64 / tot as f64)).collect::<Vec<_>>().join(", ");
        let exec = h.sass.get("smsp__sass_inst_executed").map(|n| format!(", executed {n} warp-instructions")).unwrap_or_default();
        s.findings.push(fta_prof_model::Finding {
            id: "hot-instruction".into(),
            severity: share * h.frac,
            where_: format!("{} @ {}", h.kernel, h.source.clone().unwrap_or_else(|| "no line info (build with -lineinfo)".into())),
            evidence: format!("pc+0x{:x} `{}`: {:.0}% of the kernel's PC samples (stalls: {stalls}){exec}", h.pc_offset, sass.unwrap_or_else(|| "?".into()), 100.0 * h.frac),
            confidence: 0.7,
            action: "this instruction is where the kernel waits; fix the stall reason shown at this source line".into(),
            ..Default::default()
        });
    }
}

fn hot_line_findings(s: &mut Session, lines: &[fta_gpu_metrics::deep::HotLine]) {
    let gpu_ns: f64 = s.kernels.iter().map(|k| k.total_ns as f64).sum::<f64>().max(1.0);
    for h in lines.iter().filter(|h| h.frac >= 0.02 && h.source != "(other lines)") {
        let share = s.kernels.iter().find(|k| k.name == h.kernel).map(|k| k.total_ns as f64 / gpu_ns).unwrap_or(0.0);
        let mut st: Vec<_> = h.stall.iter().collect();
        st.sort_by(|a, b| b.1.cmp(a.1));
        let tot: u32 = h.stall.values().sum::<u32>().max(1);
        let stalls = st.iter().take(3).map(|(r, n)| format!("{r} {:.0}%", 100.0 * **n as f64 / tot as f64)).collect::<Vec<_>>().join(", ");
        let src = if h.source == "?" { "no line info (build with -lineinfo)".to_string() } else { h.source.clone() };
        s.findings.push(fta_prof_model::Finding {
            id: "hot-line".into(),
            severity: share * h.frac,
            where_: format!("{} @ {src}", h.kernel),
            evidence: format!("{:.1}% of the kernel's PC samples over {} SASS instructions (stalls: {stalls})", 100.0 * h.frac, h.pcs),
            confidence: 0.7,
            action: "this source line is where the kernel spends its time; fix the stall reason shown (per-PC detail: hot-instruction findings)".into(),
            ..Default::default()
        });
    }
}

pub fn stage_share_findings(s: &mut Session, stage: &std::collections::BTreeMap<String, Vec<fta_gpu_metrics::stage::StageEntry>>) {
    let gpu_ns: f64 = s.kernels.iter().map(|k| k.total_ns as f64).sum::<f64>().max(1.0);
    for (kernel, entries) in stage {
        let share = s.kernels.iter().find(|k| &k.name == kernel).map(|k| k.total_ns as f64 / gpu_ns).unwrap_or(0.0);
        for e in entries.iter().filter(|e| e.pct >= 1.0) {
            s.findings.push(fta_prof_model::Finding {
                id: "stage-share".into(),
                severity: share * e.pct / 100.0,
                where_: format!("{kernel} @ {} / {}", e.file, e.function),
                evidence: format!("{:.1} % of kernel {kernel} is in file {} / function {} ({} PC samples)", e.pct, e.file, e.function, e.samples),
                confidence: 0.7,
                action: if e.function == "?" { "no enclosing function found (build with -lineinfo and keep the source readable at its compiled path)".into() } else { "this stage's share of the fused kernel; attack the largest stage first".into() },
                ..Default::default()
            });
        }
    }
}

fn disassemble(cubin: &Path) -> std::collections::HashMap<(String, u64), String> {
    let mut m = std::collections::HashMap::new();
    let Some(tool) = fta_gpu_static::cuda_tool("nvdisasm") else { return m };
    let Ok(o) = std::process::Command::new(tool).arg("-c").arg(cubin).output() else { return m };
    let txt = String::from_utf8_lossy(&o.stdout);
    let mut cur = String::new();
    for l in txt.lines() {
        let t = l.trim();
        if let Some(n) = t.strip_prefix(".text.").and_then(|r| r.strip_suffix(':')) { cur = n.to_string(); continue; }
        let Some(rest) = t.strip_prefix("/*") else { continue };
        let Some(close) = rest.find("*/") else { continue };
        let Ok(off) = u64::from_str_radix(rest[..close].trim(), 16) else { continue };
        let ins = rest[close + 2..].trim().trim_start_matches('{').trim().trim_end_matches(';').trim();
        if !cur.is_empty() && !ins.is_empty() { m.insert((cur.clone(), off), ins.to_string()); }
    }
    m
}

pub struct DeepResult { pub out: fta_gpu_metrics::deep::DeepOut, pub passes: u32, pub range_ms: f64, pub pc_ms: f64, pub pc_samples: u64, pub wall_s: f64 }

pub fn deep_pass(o: &Opts, picks: &[String], secs: f64) -> Result<DeepResult, String> {
    let t = Instant::now();
    let lib = metrics_injection_lib().ok_or(METRICS_HOW)?;
    let dir = std::path::absolute(o.out.join("deep")).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let out = dir.join("metrics.json");
    let _ = std::fs::remove_file(&out);
    let re = format!("^(?:{})$", picks.iter().map(|n| regex::escape(n)).collect::<Vec<_>>().join("|"));
    let env: Vec<(String, String)> = vec![
        ("CUDA_INJECTION64_PATH".into(), lib.display().to_string()),
        ("FTA_GPU_METRICS_OUT".into(), out.display().to_string()),
        ("FTA_GPU_METRICS_KERNELS".into(), re),
        ("FTA_GPU_METRICS_NKERNELS".into(), picks.len().to_string()),
        ("FTA_GPU_METRICS_SET".into(), DEEP_METRICS.join(",")),
        ("FTA_GPU_METRICS_BUDGET_S".into(), format!("{:.2}", secs * 0.85)),
        ("FTA_GPU_METRICS_SKIP".into(), o.skip_launches.to_string()),
        ("FTA_GPU_METRICS_HOT".into(), o.hot_pcs.to_string()),
        ("FTA_GPU_METRICS_HOT_LINES".into(), o.hot_lines.to_string()),
    ];
    let mut child = spawn(&o.cmd, &env, &dir.join("target.log"))?;
    while !out.exists() && t.elapsed().as_secs_f64() < secs {
        if let Ok(Some(_)) = child.try_wait() { break; }
        std::thread::sleep(Duration::from_millis(20));
    }
    let _ = child.kill();
    let _ = child.wait();
    let b = std::fs::read(&out).map_err(|_| format!("no result from the deep pass within {secs:.1} s (see {})", dir.join("target.log").display()))?;
    let d: fta_gpu_metrics::deep::DeepOut = serde_json::from_slice(&b).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(DeepResult { passes: d.passes, range_ms: d.range_ms, pc_ms: d.pc_ms, pc_samples: d.pc_samples, wall_s: t.elapsed().as_secs_f64(), out: d })
}

pub fn pick_deep_kernels(s: &Session, re: Option<&str>, k: usize) -> Vec<String> {
    let re = re.and_then(|r| regex::Regex::new(r).ok());
    s.kernel_totals().into_iter().filter(|x| re.as_ref().is_none_or(|r| r.is_match(&x.name))).take(k.max(1)).map(|x| x.name).collect()
}

fn launch_dir() -> PathBuf {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(d) = env("FTA_PROF_LAUNCH_DIR") { return d; }
    let base = if cfg!(windows) { env("LOCALAPPDATA") } else { env("XDG_CACHE_HOME").or_else(|| env("HOME").map(|h| h.join(".cache"))) };
    base.unwrap_or_else(std::env::temp_dir).join("fta-prof").join("launch")
}
fn launch_record(pid: u32) -> PathBuf { launch_dir().join(format!("{pid}.json")) }

pub fn pid_alive(pid: u32) -> bool {
    #[cfg(windows)]
    {
        extern "system" {
            fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut std::ffi::c_void;
            fn GetExitCodeProcess(h: *mut std::ffi::c_void, code: *mut u32) -> i32;
            fn CloseHandle(h: *mut std::ffi::c_void) -> i32;
        }
        unsafe {
            let h = OpenProcess(0x1000, 0, pid);
            if h.is_null() { return false; }
            let mut code = 0u32;
            let ok = GetExitCodeProcess(h, &mut code) != 0;
            CloseHandle(h);
            ok && code == 259
        }
    }
    #[cfg(not(windows))]
    { Path::new(&format!("/proc/{pid}")).exists() || std::process::Command::new("kill").args(["-0", &pid.to_string()]).stderr(Stdio::null()).status().is_ok_and(|s| s.success()) }
}

fn clean_launch_records() {
    let Ok(rd) = std::fs::read_dir(launch_dir()) else { return };
    for e in rd.flatten() {
        let p = e.path();
        let Some(pid) = p.file_stem().and_then(|s| s.to_str()).and_then(|s| s.parse::<u32>().ok()) else { continue };
        if p.extension().is_some_and(|x| x == "json") && !pid_alive(pid) { let _ = std::fs::remove_file(&p); }
    }
}

pub fn launch(cmd: &[String], out: &Path) -> Result<u32, String> {
    if cmd.is_empty() { return Err("launch -- <cmd...>".into()); }
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let lib = injection_lib().ok_or("GPU trace injection library not found (build fta-gpu-trace)")?;
    let (trace, ctl) = (std::fs::canonicalize(out).unwrap_or(out.to_path_buf()).join("gpu.fgt"), std::fs::canonicalize(out).unwrap_or(out.to_path_buf()).join("gpu.ctl"));
    let mut env = vec![("CUDA_INJECTION64_PATH".to_string(), lib.display().to_string()), ("FTA_TRACE_MODE".into(), "dormant".into())];
    env.extend(fta_gpu_trace_env(&trace, &ctl));
    no_inherit_std_handles();
    let child = spawn(cmd, &env, &out.join("target.log"))?;
    let pid = child.id();
    clean_launch_records();
    let rec = launch_record(pid);
    std::fs::create_dir_all(rec.parent().unwrap()).map_err(|e| e.to_string())?;
    std::fs::write(&rec, serde_json::json!({"pid": pid, "trace": trace, "ctl": ctl, "cmd": cmd}).to_string()).map_err(|e| e.to_string())?;
    std::mem::forget(child);
    Ok(pid)
}

pub fn attach(pid: u32, secs: f64, out: &Path, contract: Option<&Path>, hz: u32) -> Result<Bundle, String> {
    attach_with(pid, secs, out, contract, hz, true, &SteadyCfg::default())
}
pub fn attach_with(pid: u32, secs: f64, out: &Path, contract: Option<&Path>, hz: u32, use_steady: bool, scfg: &SteadyCfg) -> Result<Bundle, String> {
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let mut info = RunInfo { mode: "attach".into(), budget_s: secs, ..Default::default() };
    clean_launch_records();
    let rec: Option<serde_json::Value> = [launch_record(pid), PathBuf::from(".fta-prof").join("launch").join(format!("{pid}.json"))]
        .iter().find_map(|p| std::fs::read(p).ok().and_then(|b| serde_json::from_slice(&b).ok()));
    let gpu = rec.as_ref().and_then(|r| Some((PathBuf::from(r["trace"].as_str()?), PathBuf::from(r["ctl"].as_str()?))));
    if gpu.is_none() {
        let msg = format!("attach: pid {pid} was not started with `fta-prof launch` (no record in {}), so no GPU kernel trace: CUPTI cannot attach to a running process. This window collects CPU + NVML only. For kernels, restart it with `fta-prof launch -- <cmd>` (then attach) or `fta-prof run -- <cmd>`.", launch_dir().display());
        eprintln!("fta-prof: WARNING {msg}");
        info.notes.push(msg);
    }
    let mut s = Session::default();
    s.meta.cmd = rec.as_ref().and_then(|r| serde_json::from_value(r["cmd"].clone()).ok()).unwrap_or_else(|| vec![format!("pid:{pid}")]);
    let t_on = fta_cpu_prof::now_ns();
    if let Some((_, ctl)) = &gpu { fta_gpu_trace::control::send(ctl, &format!("on {secs}")).map_err(|e| e.to_string())?; }
    let nv = nvml_start(&mut info);
    let budget = Budget::new(secs);
    let stop_h = fta_cpu_prof::StopHandle::new();
    let cpu = cpu_thread_stop(pid, hz, secs, Some(stop_h.clone()));
    let mut live = gpu.as_ref().map(|(trace, _)| {
        let mut l = LiveGpu { path: trace.clone(), tail: fta_gpu_trace::format::Tail::open(trace).ok(), steps: LiveSteps::default(), seen: 0, open_markers: Default::default() };
        if let Some(t) = l.tail.as_mut() { let _ = t.poll(); l.seen = t.dec.out.recs.len(); }
        l
    });
    let st = steady::supervise_loop(&budget, use_steady && live.is_some(), scfg, Duration::from_millis(50), || !cpu.is_finished(), || live.as_mut().map(|l| { l.poll(); l.steps.steps() }));
    stop_h.stop();
    info.stop = match st { Stop::Exited => "attach window ended".into(), s => s.label() };
    merge_cpu(&mut s, &mut info, cpu.join().ok().map(Ok));
    if let Some(n) = nv { let c = n.finish_into(&mut s); info.gpu_other_processes = crate::measure::other_gpu_processes(&c.processes, pid); }
    if let Some((trace, ctl)) = &gpu {
        let _ = fta_gpu_trace::control::send(ctl, "off");
        std::thread::sleep(Duration::from_millis(100));
        let _ = fta_gpu_trace::control::send(ctl, "flush");
        std::thread::sleep(Duration::from_millis(600));
        let lo = s.cpu.iter().map(|c| c.ts_ns).min().map_or(t_on, |c| c.min(t_on));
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
    info.wall_s = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    let mut b = finish(s, contract, info)?;
    settle(&mut b, scfg);
    Ok(b)
}

pub fn finish(s: Session, contract: Option<&Path>, mut info: RunInfo) -> Result<Bundle, String> {
    let c = match contract { Some(p) => Some(crate::contract::Contract::load(p)?), None => None };
    let cfg = ACfg::for_session(&s);
    if s.meta.overhead_pct.is_none() { info.notes.push("profiler overhead: not reported by collectors".into()); }
    Ok(crate::finalize(s, &cfg, c.as_ref(), info))
}

#[cfg(windows)]
fn no_inherit_std_handles() {
    extern "system" {
        fn GetStdHandle(n: u32) -> *mut std::ffi::c_void;
        fn SetHandleInformation(h: *mut std::ffi::c_void, mask: u32, flags: u32) -> i32;
    }
    for n in [-11i32 as u32, -12i32 as u32] {
        unsafe { let h = GetStdHandle(n); if !h.is_null() { SetHandleInformation(h, 1, 0); } }
    }
}
#[cfg(not(windows))]
fn no_inherit_std_handles() {}

#[cfg(test)]
mod stage_tests {
    use fta_gpu_metrics::stage::{enclosing, function_ranges, rollup};

    const SRC: &str = "#include <x.h>\n\
template <int N>\n\
__device__ __forceinline__ float integrate(const float* x)\n\
{\n\
    float a = x[0];\n\
    if (a > 0) { a += 1; }\n\
    return a;\n\
}\n\
__device__ float contact(float v) {\n\
    for (int i = 0; i < 4; ++i) { v *= 2; }\n\
    return v;\n\
}\n\
__global__ void __launch_bounds__(256) step(float* x) {\n\
    x[0] = integrate<3>(x) + contact(x[1]);\n\
}\n";

    #[test]
    fn line_table_gives_enclosing_functions() {
        let r = function_ranges(SRC);
        let names: Vec<_> = r.iter().map(|f| (f.name.as_str(), f.first, f.last)).collect();
        assert_eq!(names, vec![("integrate", 2, 8), ("contact", 9, 12), ("step", 13, 15)]);
        assert_eq!(enclosing(&r, 6), Some("integrate"));
        assert_eq!(enclosing(&r, 10), Some("contact"));
        assert_eq!(enclosing(&r, 14), Some("step"));
        assert_eq!(enclosing(&r, 1), None);
    }

    #[test]
    fn stage_share_rollup_math() {
        let ranges = function_ranges(SRC);
        let samples = vec![
            ("/k/phys.cu:5".to_string(), 30u64),
            ("/k/phys.cu:6".to_string(), 20),
            ("/k/phys.cu:10".to_string(), 25),
            ("/k/phys.cu:14".to_string(), 5),
            ("/k/phys.cu:1".to_string(), 4),
            ("/k/other.cuh:7".to_string(), 6),
            ("?".to_string(), 10),
        ];
        let out = rollup(&samples, 100, |f, l| if f == "/k/phys.cu" { enclosing(&ranges, l).map(String::from) } else { None });
        let got: Vec<_> = out.iter().map(|e| (e.file.as_str(), e.function.as_str(), e.samples)).collect();
        assert_eq!(got, vec![
            ("/k/phys.cu", "integrate", 50),
            ("/k/phys.cu", "contact", 25),
            ("?", "?", 10),
            ("/k/other.cuh", "?", 6),
            ("/k/phys.cu", "step", 5),
            ("/k/phys.cu", "?", 4),
        ]);
        let pct: Vec<f64> = out.iter().map(|e| e.pct).collect();
        assert_eq!(pct, vec![50.0, 25.0, 10.0, 6.0, 5.0, 4.0]);
        assert!((pct.iter().sum::<f64>() - 100.0).abs() < 1e-9);
        assert!(pct.windows(2).all(|w| w[0] >= w[1]));

        let mut s = fta_prof_model::Session::default();
        s.kernels.push(fta_prof_model::KernelStat { name: "step".into(), total_ns: 1000, calls: 1, ..Default::default() });
        let mut m = std::collections::BTreeMap::new();
        m.insert("step".to_string(), out);
        super::stage_share_findings(&mut s, &m);
        assert_eq!(s.findings.len(), 6);
        assert_eq!(s.findings[0].id, "stage-share");
        assert!(s.findings[0].evidence.starts_with("50.0 % of kernel step is in file /k/phys.cu / function integrate"));
        assert!((s.findings[0].severity - 0.5).abs() < 1e-9);
    }
}
