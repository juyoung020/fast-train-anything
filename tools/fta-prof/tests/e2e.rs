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
    for f in ["session.json", "session.bin", "summary.json", "report.md", "trace.json", "trace.perfetto-trace", "cpu.folded", "flame-cpu.svg"] { assert!(out.join(f).exists(), "{f}"); }
    // flame CLI: top paths + tree
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).args(["--json", "flame"]).arg(&out).output().unwrap();
    let fl: serde_json::Value = serde_json::from_str(String::from_utf8_lossy(&o.stdout).trim()).unwrap();
    assert!(fl["top_paths"].as_array().unwrap().len() > 3 && fl["tree"].as_str().unwrap().contains("thread"), "{fl}");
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
    for t in ["fta_prof_run", "fta_prof_static", "fta_prof_report", "fta_prof_diff", "fta_prof_findings", "fta_prof_attach", "fta_prof_result", "fta_prof_flame", "fta_prof_roofline", "fta_prof_daemon", "fta_prof_trigger"] { assert!(s.contains(t), "{t}"); }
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
    // DAG critical path reproduces the measured window; the host sleep (cpu) and the big kernel are on it
    let cp = &v["critical_path"];
    eprintln!("critical path: {cp}");
    assert!(cp["replay_error_pct"].as_f64().unwrap() < 5.0, "{cp}");
    assert!(cp["by_kind_pct"]["cpu"].as_f64().unwrap_or(0.0) > 10.0, "{cp}");
    for f in ["trace.perfetto-trace", "flame-gpu.svg", "gpu.folded"] { assert!(out.join(f).exists(), "{f}"); }
    // what-if: removing the host sleep's effect via cpu:0 must shrink the step
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).args(["--json", "whatif"]).arg(&out).arg("cpu:0").output().unwrap();
    let w: serde_json::Value = serde_json::from_str(String::from_utf8_lossy(&o.stdout).trim()).unwrap();
    eprintln!("whatif cpu:0 -> {w}");
    assert!(w["new_step_us"].as_f64().unwrap() < 0.8 * w["step_us"].as_f64().unwrap());
    let _ = std::fs::remove_dir_all(out);
}

/// `attach --budget` ends the window on time (CPU-only target: no step signal, so the budget is the stop).
#[test]
fn attach_respects_budget() {
    let Some(py) = python() else { return };
    let fx = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/cpu_fixture.py");
    let mut target = Command::new(&py).args([fx, "600"]).stdout(std::process::Stdio::null()).spawn().unwrap();
    let out = std::env::temp_dir().join(format!("fta-prof-attach-{}", std::process::id()));
    let t = std::time::Instant::now();
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).args(["--json", "attach", "--pid", &target.id().to_string(), "--budget", "2", "--out"]).arg(&out).output().unwrap();
    let wall = t.elapsed();
    let _ = target.kill();
    let v: serde_json::Value = serde_json::from_str(String::from_utf8_lossy(&o.stdout).trim()).unwrap_or_else(|_| panic!("{}", String::from_utf8_lossy(&o.stderr)));
    eprintln!("attach wall {wall:?}: {}", v["measurement"]);
    assert!(o.status.success());
    assert_eq!(v["measurement"]["budget_s"], 2.0);
    assert!(wall.as_secs_f64() < 8.0, "{wall:?}");
    assert!(v["cpu_samples"].as_u64().unwrap() > 50);
    let _ = std::fs::remove_dir_all(out);
}

/// The daemon stops at its budget even when the target never produces GPU steps.
#[test]
fn daemon_respects_budget() {
    let Some(py) = python() else { return };
    let fx = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/cpu_fixture.py");
    let out = std::env::temp_dir().join(format!("fta-prof-daemon-{}", std::process::id()));
    let t = std::time::Instant::now();
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).args(["--json", "daemon", "--budget", "3", "--window", "0.5", "--out"]).arg(&out).args(["--", &py, fx, "600"]).output().unwrap();
    let wall = t.elapsed();
    let s = String::from_utf8_lossy(&o.stdout);
    eprintln!("daemon wall {wall:?}: {s} {}", String::from_utf8_lossy(&o.stderr));
    if s.contains("injection library not found") { return; }
    let v: serde_json::Value = serde_json::from_str(s.trim()).unwrap();
    assert_eq!(v["state"], "budget");
    assert!(v["windows"].as_u64().unwrap() >= 1);
    assert!(wall.as_secs_f64() < 6.0, "{wall:?}");
    assert!(out.join("daemon.json").exists());
    let _ = std::fs::remove_dir_all(out);
}

/// GPU daemon (FTA_GPU_TESTS=1, FTA_PROF_GPU_FIXTURE): the fixture slows its steps 2 ms -> 8 ms of host
/// sleep after 1500 steps; the daemon must save an anomaly profile and keep its overhead budget.
#[test]
fn gpu_daemon_catches_step_regression() {
    if std::env::var("FTA_GPU_TESTS").as_deref() != Ok("1") { return; }
    let Ok(exe) = std::env::var("FTA_PROF_GPU_FIXTURE") else { return };
    let out = std::env::temp_dir().join(format!("fta-prof-gpud-{}", std::process::id()));
    let t = std::time::Instant::now();
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).args(["--json", "daemon", "--budget", "20", "--window", "1", "--overhead", "50", "--out"]).arg(&out).args(["--", &exe, "1000000", "1500"]).output().unwrap();
    let v: serde_json::Value = serde_json::from_str(String::from_utf8_lossy(&o.stdout).trim()).unwrap_or_else(|_| panic!("{}", String::from_utf8_lossy(&o.stderr)));
    eprintln!("gpu daemon {:?}: {}", t.elapsed(), serde_json::to_string_pretty(&v).unwrap());
    assert_eq!(v["state"], "budget");
    assert!(t.elapsed().as_secs_f64() < 24.0);
    assert!(v["anomalies"].as_u64().unwrap() >= 1, "{v}");
    let a = out.join("anomaly-1");
    assert!(a.join("summary.json").exists() && a.join("ring.json").exists());
    let s: serde_json::Value = serde_json::from_slice(&std::fs::read(a.join("summary.json")).unwrap()).unwrap();
    assert!(s["steps"]["count"].as_u64().unwrap() > 10, "{s}");
    let _ = std::fs::remove_dir_all(out);
}

/// GPU attach (FTA_GPU_TESTS=1): `launch` then `attach` stops at steady state before the budget.
#[test]
fn gpu_attach_steady_stop() {
    if std::env::var("FTA_GPU_TESTS").as_deref() != Ok("1") { return; }
    let Ok(exe) = std::env::var("FTA_PROF_GPU_FIXTURE") else { return };
    let out = std::env::temp_dir().join(format!("fta-prof-gpua-{}", std::process::id()));
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).args(["--json", "launch", "--out"]).arg(&out).args(["--", &exe, "1000000"]).output().unwrap();
    let v: serde_json::Value = serde_json::from_str(String::from_utf8_lossy(&o.stdout).trim()).unwrap();
    let pid = v["pid"].as_u64().unwrap().to_string();
    std::thread::sleep(std::time::Duration::from_secs(2));
    let t = std::time::Instant::now();
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).args(["--json", "attach", "--pid", &pid, "--budget", "20", "--out"]).arg(out.join("w")).output().unwrap();
    let _ = Command::new("taskkill").args(["/F", "/PID", &pid]).output();
    let _ = Command::new("kill").arg(&pid).output();
    let v: serde_json::Value = serde_json::from_str(String::from_utf8_lossy(&o.stdout).trim()).unwrap_or_else(|_| panic!("{}", String::from_utf8_lossy(&o.stderr)));
    eprintln!("gpu attach {:?}: {}", t.elapsed(), v["measurement"]);
    assert!(v["measurement"]["stop"].as_str().unwrap().starts_with("steady-state"), "{}", v["measurement"]);
    assert!(t.elapsed().as_secs_f64() < 20.0);
    let _ = std::fs::remove_dir_all(out);
}
