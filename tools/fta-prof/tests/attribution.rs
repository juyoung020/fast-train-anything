//! Task B2 (end measurement): module attribution of findings and the per-kernel SOL table.
use fta_prof::output::{summary, RunInfo};
use fta_prof_model::*;

fn contract() -> (std::path::PathBuf, fta_prof::contract::Contract) {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../harness/tests/fixtures/cartpole_ppo/contract.yaml");
    let c = fta_prof::contract::Contract::load(&p).unwrap();
    (p, c)
}
fn k(name: &str, s: u64, e: u64) -> GpuEvent {
    GpuEvent { kind: GpuEventKind::Kernel { name: name.into(), grid: [64, 1, 1], block: [128, 1, 1], smem_dyn: 0, regs: 32, graph_node: None }, start_ns: s, end_ns: e, stream: 7, ..Default::default() }
}
/// 50 steps (NVTX `fta_step`) launching `void sim_step<float>(...)` and `policy_fwd(...)` only.
fn session() -> Session {
    let mut s = Session::default();
    for i in 0..50u64 {
        let t = i * 1_000_000;
        s.gpu.push(GpuEvent { kind: GpuEventKind::Nvtx { name: "fta_step".into() }, start_ns: t, end_ns: t + 900_000, thread: Some(1), ..Default::default() });
        s.gpu.push(k("void sim_step<float>(float*, int)", t + 10_000, t + 310_000));
        s.gpu.push(k("policy_fwd(float const*, float*)", t + 400_000, t + 500_000));
    }
    s.findings.push(Finding { id: "register-spill".into(), severity: 0.3, where_: "void sim_step<float>(float*, int)".into(), evidence: "64 B spilled".into(), ..Default::default() });
    s.findings.push(Finding { id: "page-faults".into(), severity: 0.06, where_: "pid 1".into(), evidence: "faults".into(), ..Default::default() });
    s
}
fn bundle() -> fta_prof::output::Bundle {
    let (_, c) = contract();
    fta_prof::finalize(session(), &fta_prof::analyze::Cfg::for_gpu("RTX 5070 Ti"), Some(&c), RunInfo { mode: "deep".into(), stop: "test".into(), ..Default::default() })
}

#[test]
fn findings_carry_module_and_slot() {
    let b = bundle();
    let f = b.session.findings.iter().find(|f| f.id == "register-spill").unwrap();
    assert!(f.evidence.contains("module=sim") && f.evidence.contains("slot=integrator") && f.evidence.contains("kernel=sim_step"), "{}", f.evidence);
    let pf = b.session.findings.iter().find(|f| f.id == "page-faults").unwrap();
    assert!(!pf.evidence.contains("module="), "not about a contract kernel: {}", pf.evidence);
    // also in the agent summary
    let v = summary(&b);
    assert!(v["findings"].as_array().unwrap().iter().any(|f| f["evidence"].as_str().unwrap_or("").contains("module=sim")), "{v}");
    // longest whole-identifier match: `policy_fwd` is not `policy_value`, `sim_step` not `sim_step_x`
    let (_, c) = contract();
    assert_eq!(c.kernel_for("policy_fwd(float const*)").unwrap().name, "policy_fwd");
    assert!(c.kernel_for("sim_step_x(float*)").is_none_or(|k| k.name != "sim_step"));
    assert_eq!(c.kernel_for("_Z8sim_stepPfi").unwrap().name, "sim_step");
}

#[test]
fn sol_table_lists_every_contract_kernel() {
    let (_, c) = contract();
    let b = bundle();
    let v = summary(&b);
    let t = v["sol_table"].as_array().unwrap();
    assert_eq!(t.len(), c.kernels.len());
    for (row, ck) in t.iter().zip(&c.kernels) {
        assert_eq!(row["kernel"], ck.name.as_str());
        assert_eq!(row["module"], ck.module.as_str());
        assert_eq!(row["slot"], ck.slot.as_str());
        for f in ["bound", "bw_pct", "flops_pct", "time_pct", "launched"] { assert!(!row[f].is_null(), "{f} missing in {row}"); }
        let launched = ck.name == "sim_step" || ck.name == "policy_fwd";
        assert_eq!(row["launched"], launched, "{row}");
        if !launched { assert_eq!(row["time_pct"], 0.0); }
    }
    let sim = t.iter().find(|r| r["kernel"] == "sim_step").unwrap();
    assert!((sim["time_pct"].as_f64().unwrap() - 75.0).abs() < 0.2, "{sim}");
    assert_eq!(sim["bound"], "latency", "measured bound (the fixture's tiny n_env is far from every ceiling): {sim}");
    assert!(b.session.kernels.iter().any(|k| k.name.contains("sim_step") && k.sol.is_some()));
    assert!(serde_json::to_vec(&v).unwrap().len() <= 8192);
}
