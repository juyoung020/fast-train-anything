//! D1 done-definition: `tfa contract check`.
use std::path::{Path, PathBuf};
use tfa::contract_check::{check, render, technique_ids, Problem};
use tfa::contract_types::{Contract, Event};
use tfa::placement_types::Vocab;
use tfa::spec_types::Spec;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}
fn fixture(f: &str) -> PathBuf {
    root().join("harness/tests/fixtures/cartpole_ppo").join(f)
}
fn load() -> (Contract, Spec) {
    (Contract::load(&fixture("contract.yaml")).unwrap(), Spec::load(&fixture("spec.yaml")).unwrap())
}
fn run(c: &Contract, s: &Spec) -> Vec<Problem> {
    let v = Vocab::load(&root().join("ontology/cards/vocab.yaml")).unwrap();
    let t = technique_ids(&root().join("ontology/index.json"), Some(&root().join("ontology/TECHNIQUES.md"))).unwrap();
    check(c, Some(s), &v, &t)
}
fn has(ps: &[Problem], rule: &str, needles: &[&str]) {
    assert!(
        ps.iter().any(|p| p.rule == rule && needles.iter().all(|n| p.msg.contains(n))),
        "expected {rule} {needles:?}, got:\n{}",
        render(ps, Path::new("c.yaml"))
    );
}

#[test]
fn accepts_cartpole_fixture() {
    let (c, s) = load();
    let ps = run(&c, &s);
    assert!(ps.is_empty(), "{}", render(&ps, Path::new("contract.yaml")));
}

#[test]
fn rejects_two_owners() {
    let (mut c, s) = load();
    // sim kernel also writes the policy-owned action buffer
    c.kernels.iter_mut().find(|k| k.name == "sim_step").unwrap().writes.push("act_buf".into());
    has(&run(&c, &s), "owner", &["buffer=act_buf", "kernel=sim_step", "policy_fwd"]);
    // a second declaration of the same buffer
    let (mut c, s) = load();
    let mut b = c.buffer("state").unwrap().clone();
    b.owner_module = "obs".into();
    c.buffers.push(b);
    has(&run(&c, &s), "owner", &["buffer=state", "twice"]);
}

#[test]
fn rejects_missing_event() {
    let (mut c, s) = load();
    c.events.clear();
    let ps = run(&c, &s);
    has(&ps, "event", &["kernel=log_copy", "buffer=loss_stats", "kernel=ppo_loss"]);
    // an event recorded before the last writer does not cover it
    let (mut c, s) = load();
    c.events = vec![Event { after: "gae".into(), before: "log_copy".into() }];
    has(&run(&c, &s), "event", &["buffer=loss_stats"]);
}

#[test]
fn rejects_unknown_technique() {
    let (mut c, s) = load();
    c.flags[0].technique_ids.push("warp-speed-magic".into());
    has(&run(&c, &s), "technique", &["flag=graph_capture", "warp-speed-magic"]);
}

#[test]
fn rejects_overlapping_module_files() {
    let (mut c, s) = load();
    c.modules.get_mut("obs").unwrap().owns_files.push("sim/kernels/*.cu".into());
    has(&run(&c, &s), "module-files", &["obs", "sim"]);
}

#[test]
fn rejects_unknown_slot() {
    let (mut c, s) = load();
    c.kernels.iter_mut().find(|k| k.name == "gae").unwrap().slot = "magic".into();
    has(&run(&c, &s), "slot", &["kernel=gae", "slot=magic"]);
    let (mut c, s) = load();
    c.kernels.iter_mut().find(|k| k.name == "gae").unwrap().parts.push("warp_drive".into());
    has(&run(&c, &s), "part", &["kernel=gae", "warp_drive"]);
}

#[test]
fn rejects_problem_size_mismatch() {
    let (mut c, s) = load();
    c.dims.insert("n_env".into(), 2.into());
    has(&run(&c, &s), "problem-size", &["n_env", "= 2", "= 8"]);
    let (mut c, s) = load();
    c.dims.remove("epochs");
    c.dims.insert("n_updates".into(), "4*n_mb".into());
    has(&run(&c, &s), "problem-size", &["epochs", "missing"]);
    // no spec at all is a failure, not a silent pass
    let (c, _) = load();
    let v = Vocab::load(&root().join("ontology/cards/vocab.yaml")).unwrap();
    let ps = check(&c, None, &v, &Default::default());
    assert!(ps.iter().any(|p| p.rule == "problem-size" && p.msg.contains("no spec")));
}

#[test]
fn rejects_read_before_write_and_undeclared_reader() {
    let (mut c, s) = load();
    // gae before the rollout: rew_buf (iteration) not yet written
    let g = c.order.iter().position(|x| matches!(x, tfa::contract_types::Step::Kernel(k) if k == "gae")).unwrap();
    let st = c.order.remove(g);
    c.order.insert(0, st);
    has(&run(&c, &s), "read-before-write", &["kernel=gae", "buffer=rew_buf"]);
    let (mut c, s) = load();
    c.buffers.iter_mut().find(|b| b.name == "state").unwrap().readers.clear();
    has(&run(&c, &s), "reader", &["buffer=state", "kernel=observe"]);
}

#[test]
fn cli_output_is_r8() {
    let dir = std::env::temp_dir().join(format!("tfa_d1_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("native")).unwrap();
    std::fs::create_dir_all(dir.join(".tfa/baseline")).unwrap();
    std::fs::copy(fixture("spec.yaml"), dir.join(".tfa/baseline/spec.yaml")).unwrap();
    let mut c = Contract::load(&fixture("contract.yaml")).unwrap();
    c.events.clear();
    c.save(&dir.join("native/contract.yaml")).unwrap();
    let exe = env!("CARGO_BIN_EXE_tfa");
    let o = std::process::Command::new(exe).args(["--root", root().to_str().unwrap(), "--project", dir.to_str().unwrap(), "contract", "check"]).output().unwrap();
    let out = String::from_utf8_lossy(&o.stdout);
    assert_eq!(o.status.code(), Some(1), "{out}");
    assert!(out.lines().count() <= 10 && out.starts_with("FAIL contract"), "{out}");
    assert!(out.contains("event:") && out.contains("add events: {after: ppo_loss, before: log_copy}"), "{out}");
    std::fs::copy(fixture("contract.yaml"), dir.join("native/contract.yaml")).unwrap();
    let o = std::process::Command::new(exe).args(["--root", root().to_str().unwrap(), "--project", dir.to_str().unwrap(), "contract", "check"]).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stdout));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rejects_rng_kernel_that_runs_twice_and_accepts_l3_truth() {
    let (mut c, s) = load();
    // reset_done also at top level: two call numberings for one site
    c.order.push(tfa::contract_types::Step::Kernel("reset_done".into()));
    has(&run(&c, &s), "rng-order", &["kernel=reset_done", "2 times"]);
    // an L3 statistics buffer names a spec invariant
    let (mut c, s) = load();
    c.buffers.iter_mut().find(|b| b.name == "ep_stats").unwrap().truth = Some("l3/ep_return".into());
    assert!(run(&c, &s).is_empty());
    c.buffers.iter_mut().find(|b| b.name == "ep_stats").unwrap().truth = Some("l3/nope".into());
    has(&run(&c, &s), "buffer", &["l3/nope"]);
}
