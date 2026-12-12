//! Machine-safety guards for GPU profiling (the profiler runs on the user's display GPU).
//!
//! * GPU hardware counters are device-exclusive: PM sampling, range profiler / kernel replay, PC sampling and
//!   SASS instrumentation take an OS file lock (`%LOCALAPPDATA%\fta-prof\gpu-session.lock`) for as long as they
//!   run (two counter sessions on one device were present at both 0xA bugchecks and the nvperf_host access
//!   violation). CUPTI activity tracing, NVML polling and CPU sampling are multi-process safe and never take
//!   it, so any number of runs can measure at once; a run that cannot get the counter lock within its budget
//!   runs without counters and says so. The OS releases the lock when the holder dies (even on kill).
//! * TDR budget: on WDDM a single GPU submission longer than `TdrDelay` (default 2 s) resets the GPU
//!   (nvlddmkm event 153, LiveKernelEvent 141); repeated resets can escalate to a bugcheck or hard hang.
//!   Replay / PC sampling / SASS instrumentation multiply a launch's duration, so kernels whose measured
//!   launch already uses a large part of the budget are never replayed or instrumented.

use fta_prof_model::{GpuEventKind, Session};
use std::collections::BTreeMap;

/// Default WDDM TDR delay (s) when the registry value is absent.
pub const TDR_DEFAULT_S: f64 = 2.0;
/// Fraction of the TDR delay a single *un-instrumented* launch may use before replay/instrumentation is refused.
/// Kernel replay with cache flush, PC sampling and SASS patching can each slow a launch several-fold.
pub const SLOWDOWN: f64 = 8.0;

/// Parse the `TdrDelay` line of `reg query HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers`.
pub fn parse_tdr_delay(reg_output: &str) -> Option<f64> {
    reg_output.lines().find(|l| l.split_whitespace().next() == Some("TdrDelay")).and_then(|l| {
        let v = l.split_whitespace().last()?;
        let n = if let Some(h) = v.strip_prefix("0x") { u64::from_str_radix(h, 16).ok()? } else { v.parse().ok()? };
        Some(n as f64)
    }).filter(|s| *s > 0.0)
}

/// Effective TDR delay of this machine (s).
pub fn tdr_delay_s() -> f64 {
    #[cfg(windows)]
    {
        if let Ok(o) = std::process::Command::new("reg").args(["query", r"HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers", "/v", "TdrDelay"]).output() {
            if let Some(s) = parse_tdr_delay(&String::from_utf8_lossy(&o.stdout)) { return s; }
        }
    }
    TDR_DEFAULT_S
}

/// Longest single launch (ns) of each kernel in the trace.
pub fn max_launch_ns(s: &Session) -> BTreeMap<String, u64> {
    let mut m = BTreeMap::new();
    for e in &s.gpu {
        if let GpuEventKind::Kernel { name, .. } = &e.kind {
            let x = m.entry(name.clone()).or_insert(0u64);
            *x = (*x).max(e.dur_ns());
        }
    }
    m
}

/// Split `picks` into (safe to replay/instrument, refused with reason). A kernel is refused if its longest
/// measured launch times [`SLOWDOWN`] exceeds `tdr_s`, or if it never appeared in the trace (unknown length).
pub fn tdr_safe_kernels(picks: &[String], max_ns: &BTreeMap<String, u64>, tdr_s: f64) -> (Vec<String>, Vec<String>) {
    let limit_ns = tdr_s * 1e9 / SLOWDOWN;
    let (mut ok, mut no) = (Vec::new(), Vec::new());
    for p in picks {
        match max_ns.get(p) {
            Some(&d) if (d as f64) <= limit_ns => ok.push(p.clone()),
            Some(&d) => no.push(format!("{p}: longest launch {:.0} ms x{SLOWDOWN:.0} replay/instrumentation slowdown would exceed the {tdr_s:.1} s GPU timeout (TDR); not replayed", d as f64 / 1e6)),
            None => no.push(format!("{p}: launch length unknown; not replayed")),
        }
    }
    (ok, no)
}

/// Exclusive, machine-wide hold on the GPU hardware counters. Dropped (or process death) releases it.
pub struct CounterLock { _f: std::fs::File }
/// Old name.
pub type SessionLock = CounterLock;

/// Counter-using collectors (skipped together when the lock is not held).
pub const COUNTER_COLLECTORS: &str = "pm-sampling, range-profiler/kernel-replay, pc-sampling, sass-instrumentation";

pub fn lock_path() -> std::path::PathBuf {
    let base = std::env::var_os("FTA_PROF_LOCK_DIR").or_else(|| std::env::var_os("LOCALAPPDATA")).map(std::path::PathBuf::from).unwrap_or_else(std::env::temp_dir);
    base.join("fta-prof").join("gpu-session.lock")
}

impl CounterLock {
    /// Take the lock if free; else `Err(holder description)` at once.
    pub fn try_acquire() -> Result<CounterLock, String> {
        let p = lock_path();
        if let Some(d) = p.parent() { let _ = std::fs::create_dir_all(d); }
        let f = std::fs::OpenOptions::new().create(true).truncate(false).read(true).write(true).open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        match f.try_lock() {
            Ok(()) => {
                use std::io::Write;
                let _ = f.set_len(0);
                let _ = writeln!(&f, "{}", std::process::id());
                Ok(CounterLock { _f: f })
            }
            Err(_) => {
                let holder = std::fs::read_to_string(&p).unwrap_or_default();
                Err(format!("GPU counters held by another fta-prof session (pid {}, lock {})", holder.trim(), p.display()))
            }
        }
    }
    /// Wait up to `max` for the lock (polling); `Err` says who held it and how long we waited.
    pub fn acquire_within(max: std::time::Duration) -> Result<CounterLock, String> {
        let t = std::time::Instant::now();
        loop {
            match Self::try_acquire() {
                Ok(l) => return Ok(l),
                Err(e) if t.elapsed() >= max => return Err(format!("{e}; waited {:.1} s", t.elapsed().as_secs_f64())),
                Err(_) => std::thread::sleep(std::time::Duration::from_millis(100).min(max.saturating_sub(t.elapsed())).max(std::time::Duration::from_millis(1))),
            }
        }
    }
    /// Old API: take the lock or fail at once.
    pub fn acquire() -> Result<CounterLock, String> { Self::try_acquire() }
}

/// Report note for counter collectors skipped because the lock was busy.
pub fn skipped_note(which: &str, why: &str) -> String {
    format!("counters skipped ({which}): {why}; trace, NVML and CPU sampling ran normally")
}
