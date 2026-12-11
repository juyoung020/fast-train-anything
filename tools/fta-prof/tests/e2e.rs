//! End-to-end: `fta-prof run --no-gpu -- python cpu_fixture.py` (no CUDA) produces CPU findings.
use std::process::Command;

fn python() -> Option<String> {
    for p in ["python", "python3"] {
        if Command::new(p).arg("--version").output().is_ok_and(|o| o.status.success()) { return Some(p.into()); }
    }
    None
}

#[test]
fn cpu_only_python_run_produces_cpu_findings() {
    let Some(py) = python() else { eprintln!("python not found, skipping"); return };
    let fx = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/cpu_fixture.py");
    let out = std::env::temp_dir().join(format!("fta-prof-e2e-{}", std::process::id()));
    let t = std::time::Instant::now();
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).args(["--json", "run", "--no-gpu", "--budget", "30", "--out"]).arg(&out).args(["--", &py, fx, "3"]).output().unwrap();
    let stdout = String::from_utf8_lossy(&o.stdout);
    eprintln!("wall {:?}\nstdout: {stdout}\nstderr: {}", t.elapsed(), String::from_utf8_lossy(&o.stderr));
    assert!(o.status.success());
    let v: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap();
    assert!(v["cpu_samples"].as_u64().unwrap() > 100, "cpu samples");
    let ids: Vec<&str> = v["findings"].as_array().unwrap().iter().map(|f| f["id"].as_str().unwrap()).collect();
    assert!(ids.contains(&"python-overhead") && ids.contains(&"lock-contention"), "{ids:?}");
    // produced by the fta-prof analyzer rules (per-thread), not only the collector
    assert!(v["findings"].as_array().unwrap().iter().any(|f| f["evidence"].as_str().unwrap().contains("in the Python interpreter:")), "{v}");
    for f in ["session.json", "session.bin", "summary.json", "report.md", "trace.json"] { assert!(out.join(f).exists(), "{f}"); }
    assert!(std::fs::metadata(out.join("summary.json")).unwrap().len() <= 8192);
    assert!(t.elapsed().as_secs() < 30);
    // report re-analysis + findings filter
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).args(["--json", "findings"]).arg(&out).args(["--min-severity", "0.1"]).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stdout));
    let _ = std::fs::remove_dir_all(out);
}

#[test]
fn budget_is_enforced_on_long_target() {
    let Some(py) = python() else { return };
    let fx = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/cpu_fixture.py");
    let out = std::env::temp_dir().join(format!("fta-prof-budget-{}", std::process::id()));
    let t = std::time::Instant::now();
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).args(["--json", "run", "--no-gpu", "--budget", "3", "--out"]).arg(&out).args(["--", &py, fx, "600"]).output().unwrap();
    let v: serde_json::Value = serde_json::from_str(String::from_utf8_lossy(&o.stdout).trim()).unwrap();
    eprintln!("budget run wall {:?}: {}", t.elapsed(), v["measurement"]);
    assert_eq!(v["measurement"]["stop"], "budget");
    assert!(t.elapsed().as_secs_f64() < 10.0, "{:?}", t.elapsed());
    let _ = std::fs::remove_dir_all(out);
}

#[test]
fn mcp_initialize_and_list() {
    use std::io::Write;
    let mut c = Command::new(env!("CARGO_BIN_EXE_fta-prof")).arg("mcp").stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).spawn().unwrap();
    c.stdin.take().unwrap().write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n").unwrap();
    let o = c.wait_with_output().unwrap();
    let s = String::from_utf8_lossy(&o.stdout);
    for t in ["fta_prof_run", "fta_prof_static", "fta_prof_report", "fta_prof_diff", "fta_prof_findings", "fta_prof_attach", "fta_prof_result"] { assert!(s.contains(t), "{t}"); }
}

/// GPU end-to-end (only with FTA_GPU_TESTS=1 and FTA_PROF_GPU_FIXTURE=<gpu_step.exe built from
/// tests/fixtures/gpu_step.cu: `nvcc -O2 -arch=sm_120 -o gpu_step.exe gpu_step.cu`).
#[test]
fn gpu_step_fixture_findings_and_steady_stop() {
    if std::env::var("FTA_GPU_TESTS").as_deref() != Ok("1") { eprintln!("FTA_GPU_TESTS!=1, skipping"); return; }
    let Ok(exe) = std::env::var("FTA_PROF_GPU_FIXTURE") else { eprintln!("FTA_PROF_GPU_FIXTURE not set, skipping"); return };
    let out = std::env::temp_dir().join(format!("fta-prof-gpu-{}", std::process::id()));
    let t = std::time::Instant::now();
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).args(["--json", "run", "--budget", "30", "--out"]).arg(&out).args(["--", &exe, "100000"]).output().unwrap();
    let v: serde_json::Value = serde_json::from_str(String::from_utf8_lossy(&o.stdout).trim()).unwrap();
    eprintln!("gpu run {:?}: {}", t.elapsed(), v["measurement"]);
    assert!(v["measurement"]["stop"].as_str().unwrap().starts_with("steady-state"));
    assert!(t.elapsed().as_secs_f64() < 30.0);
    assert_eq!(v["steps"]["source"], "nvtx:train_step");
    let ids: Vec<&str> = v["findings"].as_array().unwrap().iter().map(|f| f["id"].as_str().unwrap()).collect();
    for want in ["gpu-idle", "host-sync-in-loop", "h2d-in-step", "memcpy-pageable"] { assert!(ids.contains(&want), "{want} missing: {ids:?}"); }
    let _ = std::fs::remove_dir_all(out);
}
