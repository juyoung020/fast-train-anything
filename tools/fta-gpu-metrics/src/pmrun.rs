//! PM sampling inside the target (injection side) for fta-prof's default trace pass. PM sampling only sees
//! the GPU work of the process that runs it (from another process the target's load is invisible), so
//! `fta_gpu_trace` chains `fta_gpu_metrics_inject` (`FTA_CHAIN_INJECTION`) and this module samples from a
//! thread of the target on the primary context.
//!
//! Env: `FTA_GPU_METRICS_PM_OUT` (result JSON, enables this mode), `FTA_GPU_METRICS_PM_S` (max seconds,
//! default 30), `FTA_GPU_METRICS_PM_INTERVAL_US` (default 100), `FTA_GPU_METRICS_PM_SET` (comma list,
//! default [`crate::sets::PM_DEFAULT`]). Rewrites [`PmOut`] every 250 ms while sampling and once more at the
//! deadline, when `<out>.stop` appears (fta-prof, before stopping the target) or at process exit; `done`
//! marks a clean Stop + Disable.

use crate::ffi;
use crate::pmsamp::{PmCfg, PmSampler};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Result file: one row per sample, GPU timestamps (same clock as the CUPTI trace).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PmOut {
    pub metrics: Vec<String>,
    pub start_ns: Vec<u64>,
    pub end_ns: Vec<u64>,
    pub values: Vec<Vec<f64>>,
    pub overflow: bool,
    pub interval_us: f64,
    pub error: Option<String>,
    /// true once sampling was stopped and disabled by us (not cut off by process exit)
    pub done: bool,
}

static STOP: AtomicBool = AtomicBool::new(false);
static DONE: Mutex<Option<mpsc::Receiver<()>>> = Mutex::new(None);

fn write(out: &PathBuf, o: &PmOut) {
    let tmp = out.with_extension("tmp");
    if serde_json::to_vec(o).ok().and_then(|b| std::fs::write(&tmp, b).ok()).is_some() { let _ = std::fs::rename(&tmp, out); }
}

extern "C" fn at_exit() {
    STOP.store(true, Ordering::SeqCst);
    // let the sampler thread drain and write (bounded: the target must still exit promptly)
    if let Some(rx) = DONE.lock().ok().and_then(|mut g| g.take()) { let _ = rx.recv_timeout(Duration::from_secs(2)); }
}
extern "C" { fn atexit(cb: extern "C" fn()) -> std::os::raw::c_int; }

/// Start the sampler thread when `FTA_GPU_METRICS_PM_OUT` is set. Returns false when not configured.
pub fn init_from_env() -> bool {
    let v = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty());
    let Some(out) = v("FTA_GPU_METRICS_PM_OUT").map(PathBuf::from) else { return false };
    // fta-prof creates this file before it stops the target, so sampling is stopped and disabled cleanly
    let stop_file = out.with_extension("stop");
    let secs = v("FTA_GPU_METRICS_PM_S").and_then(|s| s.parse::<f64>().ok()).unwrap_or(30.0).max(0.1);
    let interval_us = v("FTA_GPU_METRICS_PM_INTERVAL_US").and_then(|s| s.parse::<f64>().ok()).unwrap_or(100.0).max(1.0);
    let set: Vec<String> = v("FTA_GPU_METRICS_PM_SET").map(|s| s.split(',').map(|x| x.trim().to_string()).collect())
        .unwrap_or_else(|| crate::sets::PM_DEFAULT.iter().map(|s| s.to_string()).collect());
    let (tx, rx) = mpsc::channel();
    if let Ok(mut g) = DONE.lock() { *g = Some(rx); }
    unsafe { atexit(at_exit) };
    let r = std::thread::Builder::new().name("fta-pm".into()).spawn(move || {
        let deadline = Instant::now() + Duration::from_secs_f64(secs);
        let mut o = PmOut { metrics: set.clone(), interval_us, ..Default::default() };
        let run = || -> Result<PmSampler, String> {
            let c = ffi::cuda()?;
            unsafe {
                ffi::cu((c.cuInit)(0), "cuInit")?;
                let mut ctx = std::ptr::null_mut();
                ffi::cu((c.cuDevicePrimaryCtxRetain)(&mut ctx, 0), "primary ctx")?;
                ffi::cu((c.cuCtxSetCurrent)(ctx), "set ctx")?;
            }
            let m: Vec<&str> = set.iter().map(|s| s.as_str()).collect();
            PmSampler::start(&m, &PmCfg { interval_ns: (interval_us * 1e3) as u64, hw_buffer: 64 << 20, ..Default::default() })
        };
        match run() {
            Err(e) => o.error = Some(e),
            Ok(pm) => {
                // Windows ends this thread before DLL atexit handlers run, so keep the file current while sampling
                let mut last = Instant::now();
                while !STOP.load(Ordering::Relaxed) && Instant::now() < deadline && !stop_file.exists() {
                    std::thread::sleep(Duration::from_millis(20));
                    if last.elapsed() >= Duration::from_millis(250) {
                        let s = pm.snapshot();
                        o.start_ns = s.start_ns; o.end_ns = s.end_ns; o.values = s.values; o.overflow = s.overflow;
                        write(&out, &o);
                        last = Instant::now();
                    }
                }
                match pm.stop() {
                    Ok(s) => { o.start_ns = s.start_ns; o.end_ns = s.end_ns; o.values = s.values; o.overflow = s.overflow; o.done = true; }
                    Err(e) => o.error = Some(e),
                }
            }
        }
        write(&out, &o);
        let _ = tx.send(());
    });
    if let Err(e) = r { eprintln!("fta-gpu-metrics: pm thread: {e}"); }
    true
}
