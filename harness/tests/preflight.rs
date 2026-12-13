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
fn b1_dram_ratio_diagnose() {
    case("b1_dram_ratio_diagnose");
}

#[test]
fn b2_transfer_end_check() {
    case("b2_transfer_end_check");
}

#[test]
fn b2_host_copy_lint() {
    case("b2_host_copy_lint");
}

#[test]
fn b4_shared_barrier_lint() {
    case("b4_shared_barrier_lint");
}

#[test]
fn b6_replan_numbers() {
    case("b6_replan_numbers");
}

#[test]
fn q5_glossary_check() {
    case("q5_glossary_check");
}

#[test]
fn q5_glossary_slice() {
    case("q5_glossary_slice");
}

#[test]
fn q5_glossary_learn() {
    case("q5_glossary_learn");
}

#[test]
fn q5_glossary_coined_planner() {
    case("q5_glossary_coined_planner");
}

#[test]
fn p1_same_failure_stops() {
    case("p1_same_failure_stops");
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

#[test]
fn b8_divergence_diagnose() {
    case("b8_divergence_diagnose");
}

#[test]
fn b9_copy_overlap_diagnose() {
    case("b9_copy_overlap_diagnose");
}

#[test]
fn m1_clock_uncert_remeasure() {
    case("m1_clock_uncert_remeasure");
}

#[test]
fn m1_idle_from_fta_prof() {
    case("m1_idle_from_fta_prof");
}

#[test]
fn m1_phase_times() {
    case("m1_phase_times");
}

#[test]
fn m1_phase_skeleton() {
    case("m1_phase_skeleton");
}

#[test]
fn m1_phase_decision() {
    case("m1_phase_decision");
}

#[test]
fn m2_end_checks_two_launches() {
    case("m2_end_checks_two_launches");
}

#[test]
fn r1_run_report() {
    case("r1_run_report");
}
