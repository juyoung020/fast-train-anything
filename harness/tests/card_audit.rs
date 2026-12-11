//! E3: `tfa card audit`.
use serde_json::json;
use std::path::{Path, PathBuf};
use tfa::audit_types::AuditVerdict;
use tfa::card_audit::audit;

fn contract() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cartpole_ppo/contract.yaml")
}

fn setup(name: &str, findings: serde_json::Value) -> PathBuf {
    let d = std::env::temp_dir().join(format!("tfa-audit-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("prof")).unwrap();
    std::fs::create_dir_all(d.join("placement")).unwrap();
    let summary = json!({"findings": findings, "sol_table": [
        {"kernel": "policy_fwd", "module": "policy", "slot": "mlp", "bound": "latency", "bw_pct": 4.0, "flops_pct": 2.5, "time_pct": 40.0, "launched": true},
        {"kernel": "sim_step", "module": "sim", "slot": "integrator", "bound": "memory", "bw_pct": 30.0, "flops_pct": 1.0, "time_pct": 20.0, "launched": true}]});
    std::fs::write(d.join("prof/summary.json"), summary.to_string()).unwrap();
    std::fs::write(d.join("placement/policy.yaml"), "\
- {id: smem-swizzle-bank-conflict, place: 'part:tile'}
- {id: replicated-smem-table-bank-conflict, place: 'slot:contact'}
- {id: padded-smem-rows, place: 'repair:bank-conflict'}
- {id: llm-only-trick, place: v2}
").unwrap();
    std::fs::write(d.join("placement/sim.yaml"), "- {id: llm-only-trick, place: none}\n").unwrap();
    d
}

fn finding(id: &str, sev: f64, wh: &str) -> serde_json::Value {
    json!({"id": id, "severity": sev, "where": wh, "evidence": "32-way conflicts", "techniques": []})
}

#[test]
fn finding_becomes_item_for_owner_module() {
    let d = setup("owner", json!([finding("bank-conflict", 0.2, "kernel policy_fwd"), finding("host-sync-in-loop", 0.1, "cudaStreamSynchronize")]));
    let a = audit(&d.join("prof"), &contract(), &d.join("placement"), 0.02).unwrap();
    assert_eq!(a.verdict, AuditVerdict::Repair);
    let it = &a.items["policy"][0];
    assert_eq!(it.kernel.as_deref(), Some("policy_fwd"));
    assert_eq!(it.slot.as_deref(), Some("mlp"));
    assert_eq!(it.sol.as_ref().unwrap().bound, "latency");
    assert!(it.evidence.contains("policy_fwd"));
    // no kernel named -> the step loop owner
    assert_eq!(a.items["runner"][0].finding, "host-sync-in-loop");
    assert_eq!(a.sol_table.len(), 2);
}

#[test]
fn menu_restricted_to_slot_kind() {
    let d = setup("menu", json!([finding("bank-conflict", 0.2, "policy_fwd")]));
    let a = audit(&d.join("prof"), &contract(), &d.join("placement"), 0.02).unwrap();
    let m = &a.items["policy"][0].techniques;
    assert!(m.contains(&"smem-swizzle-bank-conflict".to_string()), "{m:?}");
    // union: the placement repair entry is on the menu though fta-prof does not map it
    assert!(m.contains(&"padded-smem-rows".to_string()), "{m:?}");
    // a contact-slot technique is not on an mlp kernel's menu
    assert!(!m.contains(&"replicated-smem-table-bank-conflict".to_string()), "{m:?}");
}

#[test]
fn tiny_findings_ignored() {
    let d = setup("tiny", json!([finding("bank-conflict", 0.01, "policy_fwd")]));
    let a = audit(&d.join("prof"), &contract(), &d.join("placement"), 0.02).unwrap();
    assert_eq!(a.verdict, AuditVerdict::Clean);
    assert!(a.items.is_empty());
}

#[test]
fn clean_when_no_findings() {
    let d = setup("clean", json!([]));
    let a = audit(&d.join("prof"), &contract(), &d.join("placement"), 0.02).unwrap();
    assert_eq!(a.verdict, AuditVerdict::Clean);
    assert_eq!(a.sol_table.len(), 2);
}

#[test]
fn findings_classified_slot_vs_structural() {
    use tfa::audit_types::finding_level;
    assert_eq!(finding_level("small-kernel-launch-bound", Some("policy_fwd")), "structural");
    assert_eq!(finding_level("host-sync-in-loop", None), "structural");
    assert_eq!(finding_level("dram-bound", None), "structural");
    assert_eq!(finding_level("register-spill", Some("train_fwd")), "slot");
    assert_eq!(finding_level("dram-bound", Some("gae")), "slot");
}
