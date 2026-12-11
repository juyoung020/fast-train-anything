//! GPU tests. Run only with FTA_GPU_TESTS=1:
//!   FTA_GPU_TESTS=1 cargo test -p fta-gpu-metrics --test gpu -- --nocapture --test-threads=1
//! Counter-based tests need GPU performance-counter permission (admin, or "Allow access to the GPU
//! performance counters to all users" in the NVIDIA Control Panel / `NVreg_RestrictProfilingToAdminUsers=0`
//! on Linux). Without it they print SKIP(ERR_NVGPUCTRPERM).

use std::collections::BTreeMap;
use std::process::Command;

fn gpu() -> bool { std::env::var("FTA_GPU_TESTS").map(|v| v == "1").unwrap_or(false) }

const PERM: [&str; 2] = ["INSUFFICIENT_PRIVILEGES", "ERR_NVGPUCTRPERM"];

fn fixture() -> std::path::PathBuf {
    let st = Command::new(env!("CARGO")).args(["build", "-q", "-p", "fta-gpu-metrics", "--example", "fixture"]).status().unwrap();
    assert!(st.success());
    let mut p = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).parent().unwrap().join("debug/examples/fixture");
    if cfg!(windows) { p.set_extension("exe"); }
    p
}

#[test]
fn probe_measures_peaks() {
    if !gpu() { eprintln!("FTA_GPU_TESTS!=1; skipping"); return; }
    let d = fta_gpu_metrics::sol::probe::measure("NVIDIA GeForce RTX 5070 Ti").unwrap();
    let spec = fta_gpu_metrics::peak_for("RTX 5070 Ti").unwrap();
    eprintln!("measured: dram {:.0} GB/s ({:.0}% of spec), fp32 {:.2} TFLOP/s ({:.0}% of spec)",
        d.dram_bw / 1e9, 100.0 * d.dram_bw / spec.dram_bw, d.fp32_flops / 1e12, 100.0 * d.fp32_flops / spec.fp32_flops);
    assert!(d.dram_bw > 0.4 * spec.dram_bw && d.dram_bw < 1.1 * spec.dram_bw);
    assert!(d.fp32_flops > 0.4 * spec.fp32_flops && d.fp32_flops < 1.15 * spec.fp32_flops);
}

/// Compare 5 key metrics of the fixture kernel with `ncu --csv` within ±5 %.
#[test]
fn range_profiler_matches_ncu() {
    if !gpu() { eprintln!("FTA_GPU_TESTS!=1; skipping"); return; }
    const M: [&str; 5] = [
        "gpu__time_duration.sum", "dram__bytes_op_read.sum", "dram__bytes_op_write.sum",
        "smsp__inst_executed.sum", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    ];
    let fx = fixture();
    let ours = Command::new(&fx).arg("--self").arg(M.join(",")).output().unwrap();
    let ours_txt = format!("{}{}", String::from_utf8_lossy(&ours.stdout), String::from_utf8_lossy(&ours.stderr));
    if PERM.iter().any(|p| ours_txt.contains(p)) { eprintln!("SKIP(ERR_NVGPUCTRPERM): {ours_txt}"); return; }
    assert!(ours.status.success(), "{ours_txt}");
    eprintln!("ours:\n{ours_txt}");
    let mine: BTreeMap<String, f64> = ours_txt.lines().filter_map(|l| l.split_once('=')).filter_map(|(k, v)| Some((k.to_string(), v.parse().ok()?))).collect();

    let ncu = if cfg!(windows) { "ncu.bat" } else { "ncu" };
    let out = Command::new(ncu).args(["--csv", "--metrics", &M.join(","), fx.to_str().unwrap()]).output().expect("ncu");
    let txt = String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    if PERM.iter().any(|p| txt.contains(p)) { eprintln!("SKIP(ncu ERR_NVGPUCTRPERM)"); return; }
    let rows = fta_gpu_metrics::ncu::parse(&txt);
    let (_, theirs) = rows.iter().find(|(k, _)| k.contains("fta_copy")).expect("fta_copy row in ncu output");
    let mut bad = Vec::new();
    for m in M {
        let (a, b) = (mine[m], theirs[m]);
        let rel = if b == 0.0 { a.abs() } else { (a - b).abs() / b.abs() };
        eprintln!("{m:55} ours={a:>16.1} ncu={b:>16.1} diff={:>6.2}%", rel * 100.0);
        if rel > 0.05 { bad.push(m); }
    }
    assert!(bad.is_empty(), "outside ±5 %: {bad:?}");
}

#[test]
fn pc_and_pm_sampling_run() {
    if !gpu() { eprintln!("FTA_GPU_TESTS!=1; skipping"); return; }
    let fx = fixture();
    for mode in ["--pc", "--pm"] {
        let o = Command::new(&fx).arg(mode).output().unwrap();
        let t = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        if PERM.iter().any(|p| t.contains(p)) { eprintln!("SKIP {mode} (ERR_NVGPUCTRPERM)"); continue; }
        eprintln!("{mode}:\n{t}");
        assert!(o.status.success());
        if mode == "--pc" { assert!(t.contains("kernel=fta_copy")); } else { assert!(!t.contains("samples=0 ")); }
    }
}
