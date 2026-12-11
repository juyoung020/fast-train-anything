//! Always-on daemon: duty-cycled CUPTI trace windows over a long training run, a ring buffer of
//! recent step times and trace windows, a step-time regression trigger that saves the windows
//! around the anomaly as a full profile, remote triggers, and an overhead control loop.
//!
//! - The target runs with the injection loaded but dormant (no activity kinds enabled = ~0 cost).
//! - Every cycle the trace is switched on for `window_s`, decoded, and switched off. Steps of the
//!   window go into the step ring; the window's raw records into the window ring (bounded).
//! - Overhead control: the target-side cost while tracing (CUPTI overhead records + callback time
//!   / window wall time, EWMA) sets the off-time so that on-cost x duty <= `overhead_pct` budget.
//! - Anomaly: median step time of the window > `threshold` x the ring baseline median, and the
//!   difference is significant (Mann-Whitney p < 0.01) -> the last `keep` windows are analysed and
//!   written to `<out>/anomaly-<n>/` (same files as `fta-prof run`); the new level then becomes the
//!   baseline, so a persistent slowdown is reported once.
//! - Remote trigger: `fta-prof trigger <out> capture` (or `stop`) writes `<out>/daemon.req`;
//!   a capture saves the next window as `<out>/capture-<n>/`.
//! - Status: `<out>/daemon.json` is rewritten every cycle.
use crate::steady::{Budget, LiveSteps};
use crate::stats;
use fta_gpu_trace::format::{kind, Decoded, RawRec, Tail};
use serde_json::json;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct Opts {
    pub cmd: Vec<String>,
    /// attach to a process started with `fta-prof launch` instead of spawning `cmd`
    pub pid: Option<u32>,
    pub out: PathBuf,
    /// wall-clock budget for the daemon (0 = until the target exits or `stop`)
    pub budget_s: f64,
    pub window_s: f64,
    /// target-side profiler overhead budget, % of wall time (averaged over on + off time)
    pub overhead_pct: f64,
    pub ring_steps: usize,
    pub keep_windows: usize,
    pub threshold: f64,
    pub cooldown_windows: usize,
}
impl Default for Opts {
    fn default() -> Self {
        Opts { cmd: vec![], pid: None, out: PathBuf::from(".fta-prof/daemon"), budget_s: 0.0, window_s: 1.0, overhead_pct: 1.0, ring_steps: 4096, keep_windows: 3, threshold: 1.2, cooldown_windows: 5 }
    }
}

/// Step-time ring + regression detector.
#[derive(Debug, Default)]
pub struct Detector {
    pub ring: VecDeque<u64>,
    pub cap: usize,
    pub threshold: f64,
    pub min_baseline: usize,
}
impl Detector {
    pub fn new(cap: usize, threshold: f64) -> Self { Detector { ring: VecDeque::with_capacity(cap), cap: cap.max(16), threshold, min_baseline: 20 } }
    /// Judge a new window against the ring (before adding it). Returns (anomalous, baseline median, window median, p).
    pub fn judge(&self, window: &[u64]) -> (bool, f64, f64, f64) {
        if window.len() < 3 || self.ring.len() < self.min_baseline { return (false, 0.0, 0.0, 1.0); }
        let base: Vec<f64> = self.ring.iter().map(|&x| x as f64).collect();
        let w: Vec<f64> = window.iter().map(|&x| x as f64).collect();
        let (mb, mw) = (stats::median(&base), stats::median(&w));
        let (_, _, p) = stats::mann_whitney(&base, &w);
        (mb > 0.0 && mw > self.threshold * mb && p < 0.01, mb, mw, p)
    }
    pub fn push(&mut self, window: &[u64]) {
        for &x in window { if self.ring.len() == self.cap { self.ring.pop_front(); } self.ring.push_back(x); }
    }
}

/// Duty-cycle controller: off-time after a window so that the average overhead stays in budget.
#[derive(Debug, Clone)]
pub struct Duty { pub ewma_on_pct: Option<f64>, pub budget_pct: f64, pub max_off_s: f64 }
impl Duty {
    pub fn new(budget_pct: f64) -> Self { Duty { ewma_on_pct: None, budget_pct: budget_pct.max(0.01), max_off_s: 120.0 } }
    pub fn observe(&mut self, on_pct: f64) { self.ewma_on_pct = Some(match self.ewma_on_pct { Some(e) => 0.7 * e + 0.3 * on_pct, None => on_pct }); }
    /// off seconds after a window of `window_s`: on x w / (w + off) <= budget
    pub fn off_s(&self, window_s: f64) -> f64 {
        let on = self.ewma_on_pct.unwrap_or(self.budget_pct * 4.0); // unknown: assume costly, be conservative
        (window_s * (on / self.budget_pct - 1.0)).clamp(0.0, self.max_off_s)
    }
    pub fn duty(&self, window_s: f64) -> f64 { window_s / (window_s + self.off_s(window_s)) }
}

/// Steps of one window of raw records (NVTX ranges if present, else the kernel period).
pub fn window_steps(d: &Decoded, recs: &[RawRec]) -> Vec<u64> {
    let mut l = LiveSteps::default();
    let mut open: std::collections::HashMap<u64, (String, u64)> = Default::default();
    for r in recs {
        if r.kind == kind::KERNEL { l.push_kernel(d.str(r.name), r.start); }
        else if r.kind == kind::MARKER {
            if r.end > r.start { l.push_nvtx(d.str(r.name), r.start, r.end); }
            else if r.sub & 2 != 0 { open.insert(r.x, (d.str(r.name).to_string(), r.start)); }
            else if r.sub & 4 != 0 { if let Some((n, s0)) = open.remove(&r.x) { l.push_nvtx(&n, s0, r.start); } }
        }
    }
    l.steps()
}

/// Target-side profiler cost of a window, % of its wall time.
fn window_overhead_pct(recs: &[RawRec], callback_ns: u64, wall_ns: u64) -> f64 {
    let ov: u64 = recs.iter().filter(|r| r.kind == kind::OVERHEAD).map(|r| r.end.saturating_sub(r.start)).sum();
    100.0 * (ov + callback_ns) as f64 / wall_ns.max(1) as f64
}

struct Window { recs: Vec<RawRec>, steps: Vec<u64> }

fn save_windows(dir: &Path, d: &Decoded, wins: &VecDeque<Window>, what: &str, info_note: String) -> Result<(), String> {
    let mut dd = Decoded { header: d.header.clone(), strings: d.strings.clone(), recs: vec![], stats: d.stats.clone(), states: vec![], ..Default::default() };
    for w in wins { dd.recs.extend_from_slice(&w.recs); }
    let mut s = fta_prof_model::Session::default();
    fta_gpu_trace::convert::into_session(&dd, &mut s);
    let info = crate::output::RunInfo { mode: format!("daemon:{what}"), stop: what.into(), collectors: vec![format!("cupti-trace ({} records, {} windows)", dd.recs.len(), wins.len())], notes: vec![info_note], ..Default::default() };
    let b = crate::run::finish(s, None, info)?;
    crate::output::save(dir, &b)
}

/// Run the daemon until budget / target exit / `stop` request. Returns the final status JSON.
pub fn run(o: &Opts) -> Result<serde_json::Value, String> {
    std::fs::create_dir_all(&o.out).map_err(|e| e.to_string())?;
    let out = std::fs::canonicalize(&o.out).unwrap_or(o.out.clone());
    let t0 = Instant::now();
    let budget = (o.budget_s > 0.0).then(|| Budget::new(o.budget_s));
    // target: spawn with dormant injection, or reuse a `fta-prof launch` record
    let (pid, trace, ctl, mut child) = match o.pid {
        Some(pid) => {
            let rec: serde_json::Value = std::fs::read(PathBuf::from(".fta-prof").join("launch").join(format!("{pid}.json"))).ok().and_then(|b| serde_json::from_slice(&b).ok())
                .ok_or(format!("pid {pid} was not started with `fta-prof launch` (CUPTI cannot attach later)"))?;
            (pid, PathBuf::from(rec["trace"].as_str().unwrap_or("")), PathBuf::from(rec["ctl"].as_str().unwrap_or("")), None)
        }
        None => {
            if o.cmd.is_empty() { return Err("daemon: give -- <cmd...> or --pid".into()); }
            let lib = crate::run::injection_lib().ok_or("GPU trace injection library not found (build fta-gpu-trace)")?;
            let (trace, ctl) = (out.join("gpu.fgt"), out.join("gpu.ctl"));
            let _ = std::fs::remove_file(&trace);
            let _ = std::fs::remove_file(&ctl);
            let log = std::fs::File::create(out.join("target.log")).map_err(|e| e.to_string())?;
            let mut c = std::process::Command::new(&o.cmd[0]);
            c.args(&o.cmd[1..]).stdin(std::process::Stdio::null()).stdout(log.try_clone().map_err(|e| e.to_string())?).stderr(log)
                .env("CUDA_INJECTION64_PATH", lib).env("FTA_TRACE_MODE", "dormant").env("FTA_TRACE_OUT", &trace).env("FTA_TRACE_CTL", &ctl);
            let ch = c.spawn().map_err(|e| format!("spawn {}: {e}", o.cmd[0]))?;
            (ch.id(), trace, ctl, Some(ch))
        }
    };
    let req = out.join("daemon.req");
    let _ = std::fs::remove_file(&req);
    let mut tail: Option<Tail> = None;
    let mut det = Detector::new(o.ring_steps, o.threshold);
    let mut duty = Duty::new(o.overhead_pct);
    let mut wins: VecDeque<Window> = VecDeque::new();
    let (mut windows, mut steps_total, mut anomalies, mut captures, mut cooldown) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut last_cb = 0u64;
    let mut capture_next = false;
    let mut events: Vec<serde_json::Value> = vec![];
    let mut on_wall = 0.0f64;
    let mut last_window = json!(null);
    let stop_reason;
    let left = |b: &Option<Budget>| b.map(|b| b.remaining().as_secs_f64()).unwrap_or(f64::MAX);
    let sleep_until = |secs: f64, budget: &Option<Budget>, child: &mut Option<std::process::Child>| -> bool {
        // returns false when the budget ran out or the target exited while waiting
        let end = Instant::now() + Duration::from_secs_f64(secs.max(0.0));
        loop {
            if budget.is_some_and(|b| b.expired()) { return false; }
            if let Some(c) = child.as_mut() { if let Ok(Some(_)) = c.try_wait() { return false; } }
            let now = Instant::now();
            if now >= end { return true; }
            std::thread::sleep((end - now).min(Duration::from_millis(50)));
        }
    };
    let status = |windows, steps_total, anomalies, captures, det: &Detector, duty: &Duty, stop: &str, on_wall: f64, events: &[serde_json::Value], last_window: &serde_json::Value| json!({
        "verdict": "info", "pid": pid, "out": out.display().to_string(), "state": stop, "uptime_s": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        "windows": windows, "steps_seen": steps_total, "ring_steps": det.ring.len(),
        "baseline_step_us": stats::median(&det.ring.iter().map(|&x| x as f64).collect::<Vec<_>>()) / 1e3,
        "overhead": {"budget_pct": duty.budget_pct, "on_window_pct": duty.ewma_on_pct, "duty": duty.duty(1.0), "avg_pct": duty.ewma_on_pct.map(|e| e * on_wall / t0.elapsed().as_secs_f64().max(1e-9))},
        "anomalies": anomalies, "captures": captures, "last_window": last_window, "events": events.iter().rev().take(20).collect::<Vec<_>>(),
    });
    loop {
        // remote requests
        if let Ok(t) = std::fs::read_to_string(&req) {
            let _ = std::fs::remove_file(&req);
            match t.trim() { "stop" => { stop_reason = "stop requested".to_string(); break; } "capture" => capture_next = true, _ => {} }
        }
        if left(&budget) < o.window_s + 0.5 { stop_reason = "budget".into(); break; }
        // one traced window
        let w0 = Instant::now();
        fta_gpu_trace::control::send(&ctl, &format!("on {}", o.window_s)).map_err(|e| e.to_string())?;
        if !sleep_until(o.window_s + 0.1, &budget, &mut child) { stop_reason = if budget.is_some_and(|b| b.expired()) { "budget".into() } else { "target exited".into() }; break; }
        let _ = fta_gpu_trace::control::send(&ctl, "off");
        let _ = fta_gpu_trace::control::send(&ctl, "flush");
        // wait for the flush to land (no growth for 200 ms, max 2 s)
        let (mut len, mut since) = (u64::MAX, Instant::now());
        let fl = Instant::now();
        while fl.elapsed() < Duration::from_secs(2) {
            let l = std::fs::metadata(&trace).map(|m| m.len()).unwrap_or(0);
            if l != len { len = l; since = Instant::now(); } else if since.elapsed() > Duration::from_millis(200) { break; }
            std::thread::sleep(Duration::from_millis(20));
        }
        let wall_ns = w0.elapsed().as_nanos() as u64;
        on_wall += o.window_s;
        if tail.is_none() && trace.exists() { tail = Tail::open(&trace).ok(); }
        let Some(t) = tail.as_mut() else { windows += 1; continue };
        let _ = t.poll();
        let recs: Vec<RawRec> = std::mem::take(&mut t.dec.out.recs); // bounded memory: the decoder keeps strings only
        let steps = window_steps(&t.dec.out, &recs);
        let cb = t.dec.out.stats.callback_ns;
        let ov = window_overhead_pct(&recs, cb.saturating_sub(last_cb), (o.window_s * 1e9) as u64);
        last_cb = cb;
        duty.observe(ov);
        windows += 1;
        steps_total += steps.len();
        let (anom, mb, mw, p) = det.judge(&steps);
        last_window = json!({"steps": steps.len(), "median_step_us": stats::median(&steps.iter().map(|&x| x as f64).collect::<Vec<_>>()) / 1e3, "overhead_pct": ov, "p_vs_baseline": p, "records": recs.len()});
        wins.push_back(Window { recs, steps: steps.clone() });
        while wins.len() > o.keep_windows.max(1) { wins.pop_front(); }
        if anom && cooldown == 0 {
            anomalies += 1;
            let dir = out.join(format!("anomaly-{anomalies}"));
            let note = format!("step-time regression: window median {:.1} us vs baseline {:.1} us (x{:.2}, Mann-Whitney p={p:.2e}); saved the last {} windows", mw / 1e3, mb / 1e3, mw / mb.max(1.0), wins.len());
            let r = save_windows(&dir, &t.dec.out, &wins, "anomaly", note.clone());
            events.push(json!({"t_s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0, "event": "anomaly", "dir": dir.display().to_string(), "note": note, "error": r.err()}));
            std::fs::write(dir.join("ring.json"), serde_json::to_vec(&json!({"baseline_steps_ns": det.ring, "windows_steps_ns": wins.iter().map(|w| &w.steps).collect::<Vec<_>>()})).unwrap()).ok();
            cooldown = o.cooldown_windows;
        } else {
            cooldown = cooldown.saturating_sub(1);
        }
        if capture_next {
            capture_next = false;
            captures += 1;
            let dir = out.join(format!("capture-{captures}"));
            let last: VecDeque<Window> = wins.back().map(|w| Window { recs: w.recs.clone(), steps: w.steps.clone() }).into_iter().collect();
            let r = save_windows(&dir, &t.dec.out, &last, "capture", "remote capture request".into());
            events.push(json!({"t_s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0, "event": "capture", "dir": dir.display().to_string(), "error": r.err()}));
        }
        // a reported regression becomes the new baseline (a persistent slowdown is reported once);
        // anomalous windows inside the cooldown do not move the baseline
        if anom && cooldown == o.cooldown_windows { det.ring.clear(); det.push(&steps); } else if !anom { det.push(&steps); }
        let _ = std::fs::write(out.join("daemon.json"), status(windows, steps_total, anomalies, captures, &det, &duty, "running", on_wall, &events, &last_window).to_string());
        let _ = wall_ns;
        // overhead control: stay dormant long enough to meet the budget
        let off = duty.off_s(o.window_s).min(left(&budget));
        if !sleep_until(off, &budget, &mut child) { stop_reason = if budget.is_some_and(|b| b.expired()) { "budget".into() } else { "target exited".into() }; break; }
    }
    let _ = fta_gpu_trace::control::send(&ctl, "off");
    if let Some(mut c) = child { let _ = c.kill(); let _ = c.wait(); }
    let v = status(windows, steps_total, anomalies, captures, &det, &duty, &stop_reason, on_wall, &events, &last_window);
    let _ = std::fs::write(out.join("daemon.json"), v.to_string());
    Ok(v)
}

/// Send a request to a running daemon (`capture` | `stop`).
pub fn trigger(out: &Path, what: &str) -> Result<serde_json::Value, String> {
    if !["capture", "stop"].contains(&what) { return Err("trigger <dir> capture|stop".into()); }
    let tmp = out.join("daemon.req.tmp");
    std::fs::write(&tmp, what).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, out.join("daemon.req")).map_err(|e| e.to_string())?;
    Ok(json!({"verdict": "info", "sent": what, "dir": out.display().to_string()}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn detector_flags_regression_only() {
        let mut d = Detector::new(512, 1.2);
        let w = |base: u64, n: u64| -> Vec<u64> { (0..n).map(|i| base + (i * 37) % 200_000).collect() };
        assert!(!d.judge(&w(10_000_000, 30)).0, "no baseline yet");
        d.push(&w(10_000_000, 100));
        assert!(!d.judge(&w(10_000_000, 30)).0, "same speed");
        assert!(!d.judge(&w(11_000_000, 30)).0, "+10% is under the 1.2x threshold");
        let (a, mb, mw, p) = d.judge(&w(15_000_000, 30));
        assert!(a && mw > 1.4 * mb && p < 1e-6, "{a} {mb} {mw} {p}");
        assert!(!d.judge(&[15_000_000, 15_000_000]).0, "too few steps");
        for _ in 0..100 { d.push(&w(10_000_000, 100)); }
        assert_eq!(d.ring.len(), 512);
    }
    #[test]
    fn duty_meets_overhead_budget() {
        let mut d = Duty::new(1.0);
        assert!(d.off_s(1.0) > 0.0, "unknown cost: conservative");
        d.observe(5.0);
        // 5 % while on, 1 % budget -> on 1 s, off 4 s
        assert!((d.off_s(1.0) - 4.0).abs() < 1e-9);
        assert!((5.0 * d.duty(1.0) - 1.0).abs() < 1e-9);
        for _ in 0..20 { d.observe(0.5); }
        assert!(d.off_s(1.0) < 1e-6, "cheap tracing -> always on");
        for _ in 0..50 { d.observe(1000.0); }
        assert_eq!(d.off_s(1.0), d.max_off_s);
    }
}
