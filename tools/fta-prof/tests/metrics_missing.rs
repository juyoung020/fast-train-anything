use std::path::PathBuf;
use std::process::Command;

fn fixture() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("FTA_PROF_GPU_FIXTURE") { return Some(PathBuf::from(p)); }
    let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(if cfg!(windows) { "gpu_deep.exe" } else { "gpu_deep" });
    p.exists().then_some(p)
}



#[test]
fn missing_metrics_injection_says_how_to_build() {
    let Some(exe) = fixture() else { eprintln!("SKIP: no gpu_deep fixture"); return };
    let out = std::env::temp_dir().join(format!("fta-prof-pm-miss-{}", std::process::id()));
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).env("FTA_PROF_METRICS_INJECTION", "C:/nonexistent/fta_gpu_metrics_inject.dll")
        .args(["--json", "run", "--mode", "deep", "--budget", "6", "--deep-budget", "3", "--out"]).arg(&out).args(["--", exe.to_str().unwrap(), "3000"]).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let report = std::fs::read_to_string(out.join("report.md")).unwrap();
    assert!(report.contains("cargo build --release -p fta-gpu-metrics-inject"), "{report}");
    let _ = std::fs::remove_dir_all(out);
}
