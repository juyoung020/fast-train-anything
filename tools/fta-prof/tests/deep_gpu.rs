//! Deep mode end-to-end on `fixtures/gpu_deep.cu` (only with FTA_GPU_TESTS=1):
//!   FTA_GPU_TESTS=1 cargo test -p fta-prof --test deep_gpu -- --nocapture
//! The fixture is built with nvcc (or taken from FTA_PROF_GPU_FIXTURE). The deep pass needs the
//! `fta-gpu-metrics-inject` and `fta-gpu-trace` cdylibs, built here (`--release`). Counter asserts run when `ncu` can read GPU counters;
//! when ncu is denied too (ERR_NVGPUCTRPERM) only the plumbing (launch stats, error report) is checked.
//! Also prints the wall time of `ncu --set full` on the same kernels for comparison.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;


fn build_fixture() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("FTA_PROF_GPU_FIXTURE") { return Some(PathBuf::from(p)); }
    let src = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/gpu_deep.cu");
    let exe = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(if cfg!(windows) { "gpu_deep.exe" } else { "gpu_deep" });
    if exe.exists() && std::fs::metadata(&exe).ok()?.modified().ok()? >= std::fs::metadata(src).ok()?.modified().ok()? { return Some(exe); }
    let nvcc = format!("nvcc -O2 -arch=sm_120 -lineinfo -maxrregcount=32 -o \"{}\" \"{}\"", exe.display(), src);
    let st = if cfg!(windows) {
        // nvcc needs cl.exe: run inside the newest Visual Studio's vcvars64
        let vswhere = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe";
        let vs = Command::new(vswhere).args(["-latest", "-products", "*", "-property", "installationPath"]).output().ok()?;
        let vs = String::from_utf8_lossy(&vs.stdout).trim().to_string();
        let bat = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("build_gpu_deep.bat");
        std::fs::write(&bat, format!("@call \"{vs}\\VC\\Auxiliary\\Build\\vcvars64.bat\" >nul\r\n{nvcc}\r\n")).ok()?;
        Command::new("cmd").arg("/c").arg(&bat).output().ok()?
    } else {
        Command::new("sh").arg("-c").arg(&nvcc).output().ok()?
    };
    if !st.status.success() || !exe.exists() { eprintln!("nvcc failed: {}", String::from_utf8_lossy(&st.stderr)); return None; }
    Some(exe)
}

/// Build a cdylib that `cargo test -p fta-prof` does not build (release, respecting CARGO_TARGET_DIR) and return its path.
fn release_lib(krate: &str, file: &str) -> PathBuf {
    let ws = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let st = Command::new(cargo).current_dir(ws).args(["build", "--release", "-p", krate]).status().expect("cargo");
    assert!(st.success(), "cargo build --release -p {krate} failed");
    let target = std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from).unwrap_or_else(|| ws.join("target"));
    let name = if cfg!(windows) { format!("{file}.dll") } else { format!("lib{file}.so") };
    let p = target.join("release").join(name);
    assert!(p.exists(), "{} missing after build", p.display());
    p
}

fn ncu() -> &'static str { if cfg!(windows) { "ncu.bat" } else { "ncu" } }
fn denied(t: &str) -> bool { t.contains("ERR_NVGPUCTRPERM") || t.contains("INSUFFICIENT_PRIVILEGES") }

/// Wall seconds of `ncu --set full` on the six fixture kernels (one step), with its output.
fn ncu_full(exe: &Path) -> Option<(f64, String)> {
    let t = Instant::now();
    let o = Command::new(ncu()).args(["--set", "full", "-c", "6", "--csv"]).arg(exe).arg("1").output().ok()?;
    Some((t.elapsed().as_secs_f64(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))))
}

/// Six kernels, one textbook bottleneck each (see gpu_deep.cu). The deep pass must name each one from real
/// counters, attach instruction-level data (hot PC -> SASS -> source line) and per-level roofline bytes.
#[test]
fn deep_mode_fills_counters_for_top_kernels() {
    if std::env::var("FTA_GPU_TESTS").as_deref() != Ok("1") { eprintln!("FTA_GPU_TESTS!=1, skipping"); return; }
    let Some(exe) = build_fixture() else { eprintln!("SKIP: cannot build gpu_deep.cu (nvcc)"); return };
    let (inj, trace) = (release_lib("fta-gpu-metrics-inject", "fta_gpu_metrics_inject"), release_lib("fta-gpu-trace", "fta_gpu_trace"));
    let out = std::env::temp_dir().join(format!("fta-prof-deep-{}", std::process::id()));
    let t = Instant::now();
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).env("FTA_PROF_METRICS_INJECTION", &inj).env("FTA_PROF_INJECTION", &trace)
        .args(["--json", "run", "--mode", "deep", "--top-k", "6", "--budget", "30", "--deep-budget", "10", "--out"]).arg(&out)
        .args(["--", exe.to_str().unwrap(), "100000"]).output().unwrap();
    let deep_wall = t.elapsed().as_secs_f64();
    let stdout = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&o.stderr));
    let sess: serde_json::Value = serde_json::from_slice(&std::fs::read(out.join("session.json")).unwrap()).unwrap();
    let run: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap();
    eprintln!("deep wall {deep_wall:.2} s\nrun: {}", run["measurement"]);
    let ks = sess["kernels"].as_array().expect("kernels");
    let k = |n: &str| ks.iter().find(|k| k["name"].as_str().is_some_and(|x| x.starts_with(n))).unwrap_or_else(|| panic!("{n} not in session kernels"));
    // plumbing (no counter permission needed): occupancy-API launch stats
    let lw = k("lonely_warps(")["metrics"]["launch__waves_per_multiprocessor"].as_f64().expect("launch stats from the deep injection");
    assert!(lw < 0.1, "lonely_warps: 1 block per SM, got {lw} waves");
    assert!(deep_wall < 30.0, "budget 30 s, took {deep_wall:.1}");
    // Counter permission is decided by our own deep pass (its notes carry CUPTI's INSUFFICIENT_PRIVILEGES),
    // not by ncu: ncu can fail for unrelated reasons (another profiler on the GPU, a timeout), which used to
    // send this test down the "denied" branch with counters actually open.
    let report = std::fs::read_to_string(out.join("report.md")).unwrap();
    let notes: Vec<&str> = report.lines().filter(|l| l.starts_with("- note: deep:")).collect();
    if notes.iter().any(|l| denied(l)) {
        eprintln!("SKIP counter asserts: GPU counters are not open to this user:\n{}", notes.join("\n"));
        let _ = std::fs::remove_dir_all(out);
        return;
    }
    assert!(run["measurement"]["collectors"].as_array().unwrap().iter().any(|c| c.as_str().unwrap().starts_with("deep (")), "deep pass did not run: {notes:?}");
    match ncu_full(&exe) {
        Some((ncu_wall, txt)) if txt.contains("\"spill") => eprintln!("WALL deep-mode run (trace + deep pass, 6 kernels) {deep_wall:.2} s vs ncu --set full (6 kernels, 1 step) {ncu_wall:.2} s"),
        Some((_, txt)) => eprintln!("ncu --set full gave no kernel rows (comparison skipped):\n{}", txt.lines().take(5).collect::<Vec<_>>().join("\n")),
        None => eprintln!("ncu not found (comparison skipped)"),
    }
    {
            let f = sess["findings"].as_array().unwrap();
            for (id, kern) in [("dram-bound", "dram_copy("), ("compute-bound", "fma_loop("), ("bank-conflict", "bank_conflict("),
                               ("uncoalesced", "strided_load("), ("low-occupancy", "lonely_warps("), ("register-spill", "spill(")] {
                let hit = f.iter().find(|x| x["id"] == id && x["where_"].as_str().unwrap_or("").starts_with(kern));
                assert!(hit.is_some(), "no {id} finding for {kern}: {:?}", f.iter().map(|x| format!("{} {}", x["id"], x["where_"])).collect::<Vec<_>>());
                eprintln!("{id:15} {kern:15} {}", hit.unwrap()["evidence"]);
            }
            // per-level roofline bytes from the deep set
            for n in ["dram__bytes.sum", "lts__t_bytes.sum", "l1tex__t_bytes.sum"] {
                assert!(k("dram_copy(")["metrics"][n].as_f64().is_some_and(|v| v > 1e8), "dram_copy lacks {n}");
            }
            // instruction level: hot PC -> SASS text -> source line in gpu_deep.cu, with SASS counts for some
            let hot: Vec<_> = f.iter().filter(|x| x["id"] == "hot-instruction").collect();
            assert!(!hot.is_empty(), "no hot-instruction findings");
            assert!(hot.iter().any(|x| x["where_"].as_str().unwrap().contains("gpu_deep.cu:")), "no source line: {hot:?}");
            assert!(hot.iter().any(|x| !x["evidence"].as_str().unwrap().contains("`?`")), "no SASS text: {hot:?}");
            assert!(hot.iter().any(|x| x["evidence"].as_str().unwrap().contains("executed")), "no SASS metrics on hot PCs: {hot:?}");
            for h in hot.iter().take(4) { eprintln!("hot {} | {}", h["where_"], h["evidence"]); }
            }
    let _ = std::fs::remove_dir_all(out);
}
