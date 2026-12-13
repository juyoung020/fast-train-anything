use serde_json::Value as J;
use std::path::Path;
use std::process::Command;

fn case(id: &str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let o = Command::new(env!("CARGO_BIN_EXE_tfa"))
        .args(["--json", "--root"])
        .arg(&root)
        .args(["preflight", "--only", id])
        .env_remove("FTA_GPU_LOCK")
        .output()
        .expect("run tfa preflight");
    let out = String::from_utf8_lossy(&o.stdout);
    let v: J = out.lines().rev().find_map(|l| serde_json::from_str(l).ok()).unwrap_or_else(|| panic!("no JSON from tfa preflight:\n{out}\n{}", String::from_utf8_lossy(&o.stderr)));
    let row = v["cases"].as_array().and_then(|a| a.iter().find(|c| c["id"] == id)).cloned().unwrap_or_else(|| panic!("case {id} missing: {v}"));
    assert!(row["verdict"] == "pass" || row["verdict"] == "skip", "{id}: {}", row["reason"]);
}

#[test]
fn p1_speed_repairs() {
    case("p1_speed_repairs");
}

#[test]
fn p1_noop_repair() {
    case("p1_noop_repair");
}

#[test]
fn p2_judge_replay() {
    case("p2_judge_replay");
}

#[test]
fn p2_revert_no_candidate() {
    case("p2_revert_no_candidate");
}

#[test]
fn p3_diagnose_numbers() {
    case("p3_diagnose_numbers");
}

#[test]
fn p4_revert_consistent() {
    case("p4_revert_consistent");
}

#[test]
fn p4_failed_replan_ends() {
    case("p4_failed_replan_ends");
}

#[test]
fn p4_change_request_folded() {
    case("p4_change_request_folded");
}

#[test]
fn p5_backslash_route() {
    case("p5_backslash_route");
}

#[test]
fn p6_stale_gpu_lock() {
    case("p6_stale_gpu_lock");
}

#[test]
fn p7_prompt_lint() {
    case("p7_prompt_lint");
}

#[test]
fn q1_kart_wall_replay() {
    case("q1_kart_wall_replay");
}

#[test]
fn q1_no_vacuous_stop() {
    case("q1_no_vacuous_stop");
}

#[test]
fn q3_worker_request_from_worktree() {
    case("q3_worker_request_from_worktree");
}

#[test]
fn q3_replan_then_measure() {
    case("q3_replan_then_measure");
}

#[test]
fn q4_kbench_per_launch() {
    case("q4_kbench_per_launch");
}

#[test]
fn q4_mcp_registry_sync() {
    case("q4_mcp_registry_sync");
}

#[test]
fn every_case_has_a_test_and_fixtures() {
    let src = std::fs::read_to_string(file!()).unwrap();
    for (id, _, _) in tfa::preflight::CASES {
        assert!(src.contains(&format!("fn {id}()")), "{id} has no test");
    }
    let fx = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/preflight");
    for f in ["contract.yaml", "spec.yaml", "fake_native.py", "fake_prof.py", "fake_build.py", "stub/planner/plan/native/contract.yaml"] {
        assert!(fx.join(f).exists(), "{f}");
    }
}
