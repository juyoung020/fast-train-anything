//! G1 done-definition: `tfa report --native`.
use serde_json::json;
use std::path::{Path, PathBuf};
use tfa::native_cli::{paths, Env, NativeReportArgs};

fn project(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("tfa_report_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}
fn put(d: &Path, rel: &str, v: serde_json::Value) {
    let p = d.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, serde_json::to_string(&v).unwrap()).unwrap();
}
fn status(d: &Path, pass: bool) {
    put(d, paths::STATUS, json!({"modules": {
        "sim": {"cases": [{"name": "sim_step_t0", "layer": "L1", "pass": true}]},
        "policy": {"cases": [{"name": "mlp_fwd_t0", "layer": "L1", "pass": pass}]}},
        "written_by": "tfa verify", "at": 1}));
}
/// start 10k env-steps/s, end at `end_us` per step with 64 envs, sol ideal 1M, design 32 us/step.
fn setup(d: &Path, end_us: f64, stop: &str) {
    put(d, paths::SPEED, json!({"env_steps_per_s": 10000.0, "step_median_us": 6400.0, "env_per_step": 64, "confidence": "ok", "stop": "steady"}));
    put(d, ".tfa/final/prof/summary.json", json!({"steps": {"median_us": end_us}, "measurement": {"stop": stop}}));
    put(d, paths::SOL, json!({"min_step_s": 6.4e-5, "max_env_steps_per_s": 1.0e6,
        "kernels": [{"kernel": "sim_step", "min_time_us": 20.0}, {"kernel": "mlp", "min_time_us": 12.0}]}));
}
fn report(d: &Path) -> (tfa::unit::Outcome, String) {
    let env = Env { project: d.to_path_buf(), root: None, json: false };
    let o = tfa::native_report::run(&env, &NativeReportArgs { out: PathBuf::from(paths::REPORT_MD) }).unwrap();
    let md = std::fs::read_to_string(d.join(paths::REPORT_MD)).unwrap();
    assert!(d.join(paths::REPORT_JSON).exists());
    assert!(o.text.lines().count() <= 10, "{}", o.text);
    (o, md)
}

#[test]
fn report_contains_speedup_and_sol() {
    let d = project("speedup");
    setup(&d, 640.0, "steady");
    status(&d, true);
    let (o, md) = report(&d);
    assert_eq!(o.verdict, "pass");
    assert!(md.contains("10.0k env-steps/s"), "{md}");
    assert!(md.contains("100.0k env-steps/s") && md.contains("10.00배"), "{md}");
    assert!(md.contains("설계 하한 2.00M") && md.contains("이상 하한 1.00M"), "{md}");
    assert!(md.contains("통과"), "{md}");
    assert!(md.lines().count() <= 8, "report must be a few lines:\n{md}");
    assert_eq!(o.data["speedup_x"], json!(10.0));
}

#[test]
fn report_marks_unverified_from_status() {
    let d = project("unverified");
    setup(&d, 640.0, "steady");
    status(&d, false);
    let (o, md) = report(&d);
    assert_eq!(o.verdict, "fail");
    assert!(md.contains("미검증") && md.contains("policy/mlp_fwd_t0"), "{md}");
    assert_eq!(o.data["verified"], json!(false));
}

#[test]
fn report_shows_low_confidence() {
    let d = project("lowconf");
    setup(&d, 640.0, "budget");
    status(&d, true);
    let (_, md) = report(&d);
    assert!(md.contains("측정 신뢰도 낮음") && md.contains("끝 low"), "{md}");
}

#[test]
fn report_states_slowdown_plainly() {
    let d = project("slowdown");
    setup(&d, 12800.0, "steady");
    status(&d, true);
    let (o, md) = report(&d);
    assert!(md.contains("느려졌다") && md.contains("2.00배 느리다"), "{md}");
    assert_eq!(o.data["slowdown"], json!(true));
}
