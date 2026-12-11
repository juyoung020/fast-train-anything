//! Task B1 (start measurement): steps file, hold-until, confidence, summary fields.
use std::path::PathBuf;
use std::process::Command;

fn python() -> Option<String> {
    ["python", "python3"].into_iter().find(|p| Command::new(p).arg("--version").output().is_ok_and(|o| o.status.success())).map(String::from)
}
fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fta-prof-b1-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}
fn run(args: &[&str], tail: &[String]) -> serde_json::Value {
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).args(["--json", "run", "--no-gpu"]).args(args).arg("--").args(tail).output().unwrap();
    let s = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success(), "{s}\n{}", String::from_utf8_lossy(&o.stderr));
    serde_json::from_str(s.trim()).unwrap()
}
const FX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/steps_fixture.py");

#[test]
fn steps_file_drives_steady_stop() {
    let Some(py) = python() else { eprintln!("python not found, skipping"); return };
    let d = tmp("steady");
    let sf = d.join("steps.txt");
    let t = std::time::Instant::now();
    let v = run(&["--budget", "30", "--steps-file", sf.to_str().unwrap(), "--env-per-step", "100", "--out", d.join("prof").to_str().unwrap()],
        &[py, FX.into(), sf.display().to_string(), "steady".into(), "20".into(), "60".into()]);
    eprintln!("{:?} {}", t.elapsed(), v["measurement"]);
    assert!(v["measurement"]["stop"].as_str().unwrap().starts_with("steady-state"), "{}", v["measurement"]);
    assert!(t.elapsed().as_secs_f64() < 15.0);
    assert_eq!(v["measurement"]["confidence"], "ok");
    assert_eq!(v["steps"]["source"], "steps-file");
    let per_s = v["steps"]["per_s"].as_f64().unwrap();
    assert!((40.0..60.0).contains(&per_s), "{per_s}");
    assert!((v["env_per_s"].as_f64().unwrap() - per_s * 100.0).abs() < 1.0);
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn hold_until_prevents_early_kill() {
    let Some(py) = python() else { eprintln!("python not found, skipping"); return };
    let d = tmp("hold");
    let (sf, done) = (d.join("steps.txt"), d.join("DONE"));
    // steady steps from the start (would stop in < 1 s), DONE only after 4 s, measure budget 3 s
    let v = run(&["--budget", "3", "--steps-file", sf.to_str().unwrap(), "--hold-until", done.to_str().unwrap(), "--hold-budget", "20", "--out", d.join("prof").to_str().unwrap()],
        &[py, FX.into(), sf.display().to_string(), "steady".into(), "20".into(), "60".into(), done.display().to_string(), "4".into()]);
    eprintln!("{}", v["measurement"]);
    assert!(done.exists(), "target was killed before it finished recording");
    let h = v["measurement"]["hold_s"].as_f64().unwrap();
    assert!(h >= 3.5, "{h}");
    assert!(v["measurement"]["stop"].as_str().unwrap().starts_with("steady-state"));
    // only post-hold steps are measured: 4 s of 20 ms steps would be ~200
    assert!(v["steps"]["measured"].as_u64().unwrap() < 150, "{}", v["steps"]);
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn budget_without_steady_marks_low_confidence() {
    let Some(py) = python() else { eprintln!("python not found, skipping"); return };
    let d = tmp("low");
    let sf = d.join("steps.txt");
    let v = run(&["--budget", "3", "--steps-file", sf.to_str().unwrap(), "--out", d.join("prof").to_str().unwrap()],
        &[py, FX.into(), sf.display().to_string(), "jitter".into(), "5".into(), "60".into()]);
    eprintln!("{}", v["measurement"]);
    assert_eq!(v["measurement"]["stop"], "budget");
    assert_eq!(v["measurement"]["confidence"], "low");
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn summary_under_8kb_with_new_fields() {
    use fta_prof::output::{summary, RunInfo};
    use fta_prof_model::*;
    let mut s = Session::default();
    for i in 0..3000u64 {
        let name = format!("kernel_{}_{}", i % 30, "x".repeat(200));
        s.gpu.push(GpuEvent { kind: GpuEventKind::Kernel { name, grid: [1, 1, 1], block: [128, 1, 1], smem_dyn: 0, regs: 32, graph_node: None }, start_ns: i * 10_000, end_ns: i * 10_000 + 3_000, ..Default::default() });
        s.findings.push(Finding { id: "page-faults".into(), severity: 0.01, where_: "x".repeat(300), evidence: "y".repeat(300), ..Default::default() });
    }
    let run = RunInfo {
        mode: "trace".into(), stop: "budget".into(), hold_s: 12.5, env_per_step: Some(4096),
        gpu_other_processes: (0..50).map(|i| serde_json::json!({"pid": i, "name": "z".repeat(100), "kind": "compute"})).collect(),
        sol_table: (0..20).map(|i| serde_json::json!({"kernel": format!("k{i}"), "module": "sim", "slot": "integrator", "bound": "memory", "bw_pct": 50.0, "flops_pct": 1.0, "time_pct": 2.5, "launched": true})).collect(),
        ..Default::default()
    };
    let mut b = fta_prof::finalize(s, &fta_prof::analyze::Cfg::for_gpu("RTX 5070 Ti"), None, run);
    fta_prof::run::settle(&mut b, &Default::default());
    let v = summary(&b);
    let n = serde_json::to_vec(&v).unwrap().len();
    assert!(n <= 8192, "{n}");
    assert!(v.get("truncated").is_none(), "new fields must survive: {v}");
    assert_eq!(v["measurement"]["confidence"], "low");
    assert_eq!(v["measurement"]["hold_s"], 12.5);
    assert!(v["steps"]["per_s"].as_f64().unwrap() > 0.0);
    assert!(v["env_per_s"].as_f64().unwrap() > 0.0);
    assert!(v["gpu_other_processes"].as_array().is_some());
    assert_eq!(v["sol_table"].as_array().unwrap().len(), 20);
}
