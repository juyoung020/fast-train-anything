//! Start-measurement controls (native-rebuild plan, Task B1):
//! - `--steps-file F`: the target appends one line per finished training step; the optional first field is a
//!   timestamp in seconds (any clock, only differences are used), otherwise the time we read the line is used.
//!   These steps drive the steady-state stop and `steps.per_s` (CPU reference runs have no NVTX `fta_step`).
//! - `--hold-until F` / `--hold-budget S`: recording phase. Nothing is measured, the target is never stopped,
//!   until `F` exists (or `S` seconds pass); the measurement budget starts after that.
//! - confidence: `ok`, `low` (no steady state reached) or `shared-gpu` (another compute process on the GPU).
use serde_json::{json, Value};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Incremental reader of a steps file.
pub struct StepsFile {
    path: PathBuf,
    pos: u64,
    partial: String,
    t0: Instant,
    /// step end times (seconds)
    pub times: Vec<f64>,
    /// steps before this index belong to the hold (recording) phase
    pub start: usize,
}

impl StepsFile {
    pub fn new(path: &Path) -> Self { StepsFile { path: path.to_path_buf(), pos: 0, partial: String::new(), t0: Instant::now(), times: vec![], start: 0 } }
    pub fn poll(&mut self) {
        let Ok(mut f) = std::fs::File::open(&self.path) else { return };
        let len = f.metadata().map(|m| m.len()).unwrap_or(0);
        if len < self.pos { self.pos = 0; self.partial.clear(); } // truncated / rewritten
        if len == self.pos || f.seek(SeekFrom::Start(self.pos)).is_err() { return; }
        let mut buf = Vec::new();
        if f.read_to_end(&mut buf).is_err() { return; }
        self.pos += buf.len() as u64;
        self.partial.push_str(&String::from_utf8_lossy(&buf));
        let now = self.t0.elapsed().as_secs_f64();
        while let Some(i) = self.partial.find('\n') {
            let line: String = self.partial.drain(..=i).collect();
            let t = line.split(|c: char| c.is_whitespace() || c == ',').find(|x| !x.is_empty()).and_then(|x| x.parse::<f64>().ok()).filter(|x| x.is_finite());
            self.times.push(t.unwrap_or(now));
        }
    }
    /// Mark everything read so far as recording phase.
    pub fn begin_measure(&mut self) { self.poll(); self.start = self.times.len(); }
    /// Durations (ns) of measured steps (the first measured line only marks the start).
    pub fn steps_ns(&self) -> Vec<u64> {
        let t = &self.times[self.start.saturating_sub(usize::from(self.start > 0))..];
        t.windows(2).map(|w| ((w[1] - w[0]).max(0.0) * 1e9).round() as u64).collect()
    }
}

/// Wait in the recording phase: until `hold` exists, `hold_budget_s` passes or the target exits.
/// Returns (seconds held, whether the target is still alive, note).
pub fn hold(hold: &Path, hold_budget_s: f64, mut alive: impl FnMut() -> bool, mut tick: impl FnMut()) -> (f64, bool, Option<String>) {
    let t = Instant::now();
    loop {
        if hold.exists() { return (t.elapsed().as_secs_f64(), true, None); }
        if !alive() { return (t.elapsed().as_secs_f64(), false, Some(format!("target exited before {} appeared", hold.display()))); }
        if t.elapsed().as_secs_f64() >= hold_budget_s {
            return (t.elapsed().as_secs_f64(), true, Some(format!("hold budget {hold_budget_s:.0} s reached before {} appeared; measuring anyway", hold.display())));
        }
        tick();
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// Median of the post-warm-up steps (all of them when there are too few).
pub fn median_ns(steps: &[u64], warmup: usize) -> u64 {
    let mut v: Vec<u64> = if steps.len() > warmup * 2 { steps[warmup..].to_vec() } else { steps.to_vec() };
    if v.is_empty() { return 0; }
    v.sort_unstable();
    v[v.len() / 2]
}

/// `ok` | `low` | `shared-gpu`. Low wins: a measurement that never settled is low whatever else is true.
pub fn confidence(stop: &str, measured_steps: usize, min_steps: usize, other_compute: bool) -> String {
    let settled = stop.starts_with("steady-state") || ((stop == "target exited" || stop == "attach window ended") && measured_steps >= min_steps);
    if !settled { "low".into() } else if other_compute { "shared-gpu".into() } else { "ok".into() }
}

/// Other processes seen on the GPU during the run (not the target, not us), one entry per pid.
pub fn other_gpu_processes(snaps: &[(u64, Vec<fta_nvml::GpuProcess>)], target_pid: u32) -> Vec<Value> {
    let me = std::process::id();
    let mut seen = std::collections::BTreeMap::new();
    for (_, ps) in snaps {
        for p in ps.iter().filter(|p| p.pid != target_pid && p.pid != me) {
            seen.entry(p.pid).or_insert_with(|| json!({"pid": p.pid, "name": p.name, "kind": p.kind, "used_mem_mb": p.used_mem_b.map(|b| b / (1 << 20))}));
        }
    }
    seen.into_values().collect()
}
/// Only compute work competes with the measurement (WDDM lists every desktop app as graphics).
pub fn has_other_compute(v: &[Value]) -> bool { v.iter().any(|p| p["kind"].as_str().is_some_and(|k| k.contains("compute"))) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn steps_file_parses_timestamps_and_skips_hold_phase() {
        let p = std::env::temp_dir().join(format!("fta-steps-{}.txt", std::process::id()));
        std::fs::write(&p, "1.0\n1.5\n").unwrap();
        let mut s = StepsFile::new(&p);
        s.begin_measure();
        assert_eq!(s.start, 2);
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().append(true).open(&p).unwrap();
        write!(f, "1.6 step=3\n1.7\n1.8").unwrap(); // last line incomplete
        s.poll();
        assert_eq!(s.steps_ns(), vec![100_000_000, 100_000_000]);
        writeln!(f).unwrap();
        s.poll();
        assert_eq!(s.steps_ns().len(), 3);
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    fn confidence_rules() {
        assert_eq!(confidence("budget", 500, 25, false), "low");
        assert_eq!(confidence("steady-state after 30 steps (cv 1.00%)", 30, 25, false), "ok");
        assert_eq!(confidence("steady-state after 30 steps (cv 1.00%)", 30, 25, true), "shared-gpu");
        assert_eq!(confidence("target exited", 3, 25, false), "low");
        assert_eq!(confidence("target exited", 300, 25, false), "ok");
    }
}
