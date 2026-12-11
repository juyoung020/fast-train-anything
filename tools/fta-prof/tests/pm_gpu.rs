//! PM sampling on the default `fta-prof run` path (only with FTA_GPU_TESTS=1):
//!   FTA_GPU_TESTS=1 cargo test -p fta-prof --test pm_gpu -- --nocapture
//! The trace injection chains `fta_gpu_metrics_inject` (FTA_CHAIN_INJECTION), which PM-samples inside the
//! target. Checks: a series was written next to the trace, it is on the CUPTI trace clock, and it shows the
//! fixture's kernels for what they are (DRAM-saturating copy vs register-only FFMA loop).
//! Fixture: FTA_PROF_GPU_FIXTURE or `fixtures/gpu_deep.cu` built by the deep_gpu test.
use std::path::PathBuf;
use std::process::Command;

fn fixture() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("FTA_PROF_GPU_FIXTURE") { return Some(PathBuf::from(p)); }
    let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(if cfg!(windows) { "gpu_deep.exe" } else { "gpu_deep" });
    p.exists().then_some(p)
}

fn denied(t: &str) -> bool { t.contains("ERR_NVGPUCTRPERM") || t.contains("INSUFFICIENT_PRIVILEGES") }

#[test]
fn default_run_collects_pm_series_inside_target() {
    if std::env::var("FTA_GPU_TESTS").as_deref() != Ok("1") { eprintln!("FTA_GPU_TESTS!=1, skipping"); return; }
    let Some(exe) = fixture() else { eprintln!("SKIP: no gpu_deep fixture (run deep_gpu first or set FTA_PROF_GPU_FIXTURE)"); return };
    for p in ["fta-gpu-metrics-inject", "fta-gpu-trace"] {
        let st = Command::new(env!("CARGO")).args(["build", "-q", "-p", p]).args(if cfg!(debug_assertions) { &[][..] } else { &["--release"][..] }).status().unwrap();
        assert!(st.success(), "cargo build -p {p}");
    }
    let out = std::env::temp_dir().join(format!("fta-prof-pm-{}", std::process::id()));
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).args(["--json", "run", "--budget", "8", "--out"]).arg(&out)
        .args(["--", exe.to_str().unwrap(), "100000"]).output().unwrap();
    let stdout = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&o.stderr));
    let run: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap();
    eprintln!("run: {}", run["measurement"]);
    let pm: fta_gpu_metrics::pmrun::PmOut = serde_json::from_slice(&std::fs::read(out.join("pm.json")).expect("pm.json")).unwrap();
    if let Some(e) = &pm.error {
        assert!(denied(e), "pm sampling failed: {e}");
        eprintln!("SKIP counter asserts: {e}");
        return;
    }
    let n = pm.start_ns.len();
    let span_ms = (pm.end_ns[n - 1] - pm.start_ns[0]) as f64 / 1e6;
    eprintln!("pm: {n} samples over {span_ms:.0} ms");
    assert!(n > 1000, "{n} samples");
    assert!(pm.start_ns.windows(2).all(|w| w[0] <= w[1]) && pm.start_ns.iter().zip(&pm.end_ns).all(|(a, b)| a <= b), "monotonic timestamps");
    assert!(run["measurement"]["collectors"].as_array().unwrap().iter().any(|c| c.as_str().unwrap().starts_with("pm-sampling (")), "collector line");

    // same clock as the trace: mean DRAM throughput over dram_copy's spans vs over fma_loop's spans
    let sess: serde_json::Value = serde_json::from_slice(&std::fs::read(out.join("session.json")).unwrap()).unwrap();
    let col = |m: &str| pm.values[pm.metrics.iter().position(|x| x == m).unwrap_or_else(|| panic!("no {m}"))].clone();
    let dram = col("dram__throughput.avg.pct_of_peak_sustained_elapsed");
    let mean_over = |name: &str| -> f64 {
        let (mut w, mut ws) = (0.0, 0.0);
        for e in sess["gpu"].as_array().unwrap() {
            let Some(k) = e["kind"].get("Kernel") else { continue };
            if !k["name"].as_str().unwrap().starts_with(name) { continue; }
            let (a, b) = (e["start_ns"].as_u64().unwrap(), e["end_ns"].as_u64().unwrap());
            let lo = pm.end_ns.partition_point(|&x| x <= a);
            for i in lo..n {
                if pm.start_ns[i] >= b { break; }
                let d = (pm.end_ns[i].min(b) - pm.start_ns[i].max(a)) as f64;
                ws += dram[i] * d; w += d;
            }
        }
        assert!(w > 0.0, "no PM samples overlap {name} kernels: wrong clock?");
        ws / w
    };
    let (copy, fma) = (mean_over("dram_copy("), mean_over("fma_loop("));
    eprintln!("dram throughput during dram_copy {copy:.1}%, during fma_loop {fma:.1}%");
    assert!(copy > 60.0, "dram_copy streams 256 MiB per launch: {copy:.1}%");
    assert!(fma < 10.0, "fma_loop touches no memory: {fma:.1}%");
    let _ = std::fs::remove_dir_all(out);
}
