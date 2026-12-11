//! Deep mode end-to-end on `fixtures/gpu_step.cu` (only with FTA_GPU_TESTS=1):
//!   FTA_GPU_TESTS=1 cargo test -p fta-prof --test deep_gpu -- --nocapture
//! The fixture is built with nvcc (or taken from FTA_PROF_GPU_FIXTURE). The deep pass needs the
//! `fta-gpu-metrics-inject` cdylib, built here. Counter asserts run when `ncu` can read GPU counters;
//! when ncu is denied too (ERR_NVGPUCTRPERM) only the plumbing (launch stats, error report) is checked.
//! Also prints the wall time of `ncu --set full` on the same two kernels for comparison.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

fn target_dir() -> PathBuf { PathBuf::from(env!("CARGO_TARGET_TMPDIR")).parent().unwrap().to_path_buf() }

fn build_fixture() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("FTA_PROF_GPU_FIXTURE") { return Some(PathBuf::from(p)); }
    let src = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/gpu_step.cu");
    let exe = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(if cfg!(windows) { "gpu_step.exe" } else { "gpu_step" });
    if exe.exists() && std::fs::metadata(&exe).ok()?.modified().ok()? >= std::fs::metadata(src).ok()?.modified().ok()? { return Some(exe); }
    let nvcc = format!("nvcc -O2 -arch=sm_120 -lineinfo -o \"{}\" \"{}\"", exe.display(), src);
    let st = if cfg!(windows) {
        // nvcc needs cl.exe: run inside the newest Visual Studio's vcvars64
        let vswhere = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe";
        let vs = Command::new(vswhere).args(["-latest", "-products", "*", "-property", "installationPath"]).output().ok()?;
        let vs = String::from_utf8_lossy(&vs.stdout).trim().to_string();
        let bat = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("build_gpu_step.bat");
        std::fs::write(&bat, format!("@call \"{vs}\\VC\\Auxiliary\\Build\\vcvars64.bat\" >nul\r\n{nvcc}\r\n")).ok()?;
        Command::new("cmd").arg("/c").arg(&bat).output().ok()?
    } else {
        Command::new("sh").arg("-c").arg(&nvcc).output().ok()?
    };
    if !st.status.success() || !exe.exists() { eprintln!("nvcc failed: {}", String::from_utf8_lossy(&st.stderr)); return None; }
    Some(exe)
}

fn build_injection() -> PathBuf {
    let st = Command::new(env!("CARGO")).args(["build", "-q", "-p", "fta-gpu-metrics-inject"]).status().unwrap();
    assert!(st.success(), "cargo build -p fta-gpu-metrics-inject");
    target_dir().join("debug").join(if cfg!(windows) { "fta_gpu_metrics_inject.dll" } else { "libfta_gpu_metrics_inject.so" })
}

fn ncu() -> &'static str { if cfg!(windows) { "ncu.bat" } else { "ncu" } }
fn denied(t: &str) -> bool { t.contains("ERR_NVGPUCTRPERM") || t.contains("INSUFFICIENT_PRIVILEGES") }

/// (counters allowed, ncu --set full wall seconds on the two fixture kernels)
fn ncu_full(exe: &Path) -> Option<(bool, f64)> {
    let t = Instant::now();
    let o = Command::new(ncu()).args(["--set", "full", "-k", "regex:^(big|tiny)$", "-c", "2", "--csv"]).arg(exe).arg("20").output().ok()?;
    let txt = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    Some((!denied(&txt) && txt.contains("\"big")), t.elapsed().as_secs_f64()))
}

#[test]
fn deep_mode_fills_counters_for_top_kernels() {
    if std::env::var("FTA_GPU_TESTS").as_deref() != Ok("1") { eprintln!("FTA_GPU_TESTS!=1, skipping"); return; }
    let Some(exe) = build_fixture() else { eprintln!("SKIP: cannot build gpu_step.cu (nvcc)"); return };
    let inj = build_injection();
    let out = std::env::temp_dir().join(format!("fta-prof-deep-{}", std::process::id()));
    let t = Instant::now();
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).env("FTA_PROF_METRICS_INJECTION", &inj)
        .args(["--json", "run", "--mode", "deep", "--top-k", "2", "--budget", "30", "--deep-budget", "10", "--out"]).arg(&out)
        .args(["--", exe.to_str().unwrap(), "100000"]).output().unwrap();
    let deep_wall = t.elapsed().as_secs_f64();
    let stdout = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&o.stderr));
    let sess: serde_json::Value = serde_json::from_slice(&std::fs::read(out.join("session.json")).unwrap()).unwrap();
    let run: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap();
    let ks = sess["kernels"].as_array().expect("kernels");
    let k = |n: &str| ks.iter().find(|k| k["name"].as_str().is_some_and(|x| x.starts_with(n))).unwrap_or_else(|| panic!("{n} not in session kernels"));
    let (big, tiny) = (k("big("), k("tiny("));
    eprintln!("deep wall {deep_wall:.2} s\nrun: {}\nbig: {}\ntiny: {}", run["measurement"], big["metrics"], tiny["metrics"]);

    // plumbing (no counter permission needed): injection loaded, saw both kernels, occupancy API stats
    let waves = big["metrics"]["launch__waves_per_multiprocessor"].as_f64().expect("launch stats from the deep injection");
    assert!(waves > 1.0, "big launches 16384 blocks -> many waves, got {waves}");
    assert!(tiny["metrics"]["launch__waves_per_multiprocessor"].as_f64().unwrap() < 0.01);
    assert!(deep_wall < 30.0, "budget 30 s, took {deep_wall:.1}");

    let ncu_res = ncu_full(&exe);
    match ncu_res {
        Some((true, ncu_wall)) => {
            eprintln!("WALL deep-mode run (trace + deep pass) {deep_wall:.2} s vs ncu --set full (2 kernels, 20 steps) {ncu_wall:.2} s");
            let m = |k: &serde_json::Value, n: &str| k["metrics"][n].as_f64().unwrap_or_else(|| panic!("{} lacks {n}: {}", k["name"], k["metrics"]));
            // big: reads and writes 4M floats once (16.8 MB each way), caches flushed before each pass
            let rd = m(big, "dram__bytes_op_read.sum");
            assert!((rd / 16.777e6 - 1.0).abs() < 0.10, "big dram read {rd}");
            assert!(m(big, "gpu__time_duration.sum") > 0.0);
            assert!(m(big, "sm__warps_active.avg.pct_of_peak_sustained_active") > 40.0);
            assert!(m(tiny, "sm__warps_active.avg.pct_of_peak_sustained_active") < 10.0);
            let spr = m(big, "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum") / m(big, "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum");
            assert!((3.5..=4.5).contains(&spr), "coalesced float loads = 4 sectors/request, got {spr}");
            assert!(big["sol"].is_object(), "counter SOL for big");
            assert!(big["stall"].as_object().is_some_and(|s| !s.is_empty()), "PC-sampling stalls for big");
            let f = sess["findings"].as_array().unwrap();
            let bound = f.iter().find(|x| ["dram-bound", "compute-bound", "latency-bound"].contains(&x["id"].as_str().unwrap()) && x["where_"].as_str().unwrap_or("").starts_with("big("));
            let bound = bound.unwrap_or_else(|| panic!("no SOL finding for big: {f:?}"));
            assert!(bound["evidence"].as_str().unwrap().starts_with("counters:"), "{bound}");
        }
        Some((false, _)) => {
            eprintln!("SKIP counter asserts: ncu is denied too (ERR_NVGPUCTRPERM)");
            let report = std::fs::read_to_string(out.join("report.md")).unwrap();
            assert!(denied(&report), "deep pass should report the permission error in report.md notes:\n{report}");
        }
        None => eprintln!("SKIP counter asserts: ncu not found"),
    }
    let _ = std::fs::remove_dir_all(out);
}
