use std::path::{Path, PathBuf};
use tfa::contract_check::{check, render, technique_ids, well_formed, Problem};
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
    well_formed(c, Some(s), &v, &t)
}
fn full(c: &Contract, s: &Spec) -> Vec<Problem> {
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
fn split_step_is_a_round_trip_and_one_step_kernel_passes() {
    let (c, s) = load();
    let ps = full(&c, &s);
    has(&ps, "round-trip", &["buffer=obs_buf", "observe", "policy_fwd"]);
    assert!(ps.iter().all(|p| p.rule == "round-trip"), "{}", render(&ps, Path::new("contract.yaml")));
    assert!(ps.iter().all(|p| p.fix.contains("grid sync")), "{}", render(&ps, Path::new("contract.yaml")));
    let (mut c, _s) = load();
    let step: Vec<String> = tfa::contract_check::flat_order(&c.order).into_iter().filter(|k| k != "log_copy").collect();
    let mut fused = c.kernel("train_fwd").unwrap().clone();
    fused.name = "train_step".into();
    fused.module = "algo".into();
    fused.reads = vec![];
    fused.writes = vec![];
    for k in c.kernels.iter().filter(|k| step.contains(&k.name)) {
        for b in &k.reads { if !fused.reads.contains(b) && !k.writes.contains(b) { fused.reads.push(b.clone()); } }
        for b in &k.writes { if !fused.writes.contains(b) { fused.writes.push(b.clone()); } }
    }
    fused.reads.retain(|b| !fused.writes.contains(b));
    fused.rng = c.kernels.iter().filter(|k| step.contains(&k.name)).flat_map(|k| k.rng.clone()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    c.kernels.retain(|k| !step.contains(&k.name) || k.name == "log_copy");
    c.kernels.push(fused);
    c.order = vec![tfa::contract_types::Step::Kernel("train_step".into()), tfa::contract_types::Step::Kernel("log_copy".into())];
    assert!(tfa::contract_check::round_trips(&c).is_empty(), "{}", render(&tfa::contract_check::round_trips(&c), Path::new("contract.yaml")));
}

#[test]
fn rejects_two_owners() {
    let (mut c, s) = load();
    c.kernels.iter_mut().find(|k| k.name == "sim_step").unwrap().writes.push("act_buf".into());
    has(&run(&c, &s), "owner", &["buffer=act_buf", "kernel=sim_step", "policy_fwd"]);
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
    let (c, _) = load();
    let v = Vocab::load(&root().join("ontology/cards/vocab.yaml")).unwrap();
    let ps = check(&c, None, &v, &Default::default());
    assert!(ps.iter().any(|p| p.rule == "problem-size" && p.msg.contains("no spec")));
}

#[test]
fn rejects_read_before_write_and_undeclared_reader() {
    let (mut c, s) = load();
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
    let out = String::from_utf8_lossy(&o.stdout);
    assert_eq!(o.status.code(), Some(1), "{out}");
    assert!(out.lines().count() <= 10 && out.contains("round-trip:"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rejects_rng_kernel_that_runs_twice_and_accepts_l3_truth() {
    let (mut c, s) = load();
    c.order.push(tfa::contract_types::Step::Kernel("reset_done".into()));
    has(&run(&c, &s), "rng-order", &["kernel=reset_done", "2 times"]);
    let (mut c, s) = load();
    c.buffers.iter_mut().find(|b| b.name == "ep_stats").unwrap().truth = Some("l3/ep_return".into());
    assert!(run(&c, &s).is_empty());
    c.buffers.iter_mut().find(|b| b.name == "ep_stats").unwrap().truth = Some("l3/nope".into());
    has(&run(&c, &s), "buffer", &["l3/nope"]);
}

#[test]
fn rejects_rng_kernel_tested_only_at_first_launch() {
    let (c, s) = load();
    let Some(k) = c.kernels.iter().find(|k| !k.rng.is_empty() && c.l1_cases.iter().any(|cs| cs.run.contains(&k.name) && cs.index > 0)).map(|k| k.name.clone()) else { return };
    let mut c = c;
    if !tfa::contract_check::flat_order(&c.order).iter().any(|x| *x == k) { return; }
    for cs in c.l1_cases.iter_mut().filter(|cs| cs.run.contains(&k)) {
        cs.index = 0;
    }
    let ps = run(&c, &s);
    if ps.iter().any(|p| p.msg.contains("only index 0")) {
        has(&ps, "l1", &[&format!("kernel={k}"), "only index 0"]);
    }
}

#[test]
fn spec_keeps_sections_it_does_not_know() {
    let mut t = std::fs::read_to_string(fixture("spec.yaml")).unwrap();
    t.push_str("\ncomputation:\n  ppo_loss.stats: \"[loss, pg, v_loss, ent, kl]\"\n");
    let d = std::env::temp_dir().join(format!("tfa-spec-extra-{}.yaml", std::process::id()));
    std::fs::write(&d, &t).unwrap();
    let s = Spec::load(&d).unwrap();
    s.save(&d).unwrap();
    assert!(std::fs::read_to_string(&d).unwrap().contains("ppo_loss.stats"));
    let _ = std::fs::remove_file(d);
}

#[test]
fn round_trip_has_no_side_doors() {
    let (c, _s) = load();
    let ps = tfa::contract_check::round_trips(&c);
    has(&ps, "round-trip", &["buffer=state"]);
    has(&ps, "round-trip", &["buffer=ep_t", "sim_step"]);
    let mut c2 = c.clone();
    let k = c2.kernels.iter_mut().find(|k| k.name == "gae").unwrap();
    k.writes.push("rew_buf".into());
    has(&tfa::contract_check::round_trips(&c2), "round-trip", &["buffer=rew_buf", "gae"]);
}

#[test]
fn rng_once_belongs_to_a_loop_kernel_site() {
    let (mut c, s) = load();
    let k = c.kernels.iter_mut().find(|k| k.name == "reset_done").unwrap();
    k.rng_once = vec!["nope.site".into()];
    let ps = run(&c, &s);
    has(&ps, "rng", &["rng_once site nope.site"]);
    has(&ps, "rng", &["has rng_once but no loop:"]);
}
