//! T0 done-definition tests for the frozen formats.
use std::path::{Path, PathBuf};
use tfa::contract_types::{Contract, Step};
use tfa::placement_types::{load_placement, save_placement, Place, Placement, Vocab};
use tfa::spec_types::Spec;
use tfa::status_types::{CaseStatus, ModuleStatus, Status, WRITER};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}
fn fixture(f: &str) -> PathBuf {
    root().join("harness/tests/fixtures/cartpole_ppo").join(f)
}

#[test]
fn contract_fixture_roundtrip() {
    let c = Contract::load(&fixture("contract.yaml")).unwrap();
    assert_eq!(Contract::parse(&c.to_yaml().unwrap()).unwrap(), c);
    let vocab = Vocab::load(&root().join("ontology/cards/vocab.yaml")).unwrap();
    let idx: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root().join("ontology/index.json")).unwrap()).unwrap();
    for k in &c.kernels {
        assert!(vocab.has_slot(&k.slot), "{}: slot {}", k.name, k.slot);
        for p in &k.parts {
            assert!(vocab.has_part(p), "{}: part {p}", k.name);
        }
        for b in k.reads.iter().chain(&k.writes) {
            assert!(c.buffer(b).is_some(), "{}: buffer {b}", k.name);
        }
        let decl = &c.modules[&k.module];
        assert!(decl.slots.contains(&k.name), "{} missing from modules.{}.slots", k.name, k.module);
    }
    for f in &c.flags {
        for id in &f.technique_ids {
            assert!(idx["techniques"].get(id).is_some(), "flag {}: unknown technique {id}", f.name);
        }
    }
    fn names(s: &[Step], out: &mut Vec<String>) {
        for x in s {
            match x {
                Step::Kernel(k) => out.push(k.clone()),
                Step::Repeat(r) => names(&r.body, out),
            }
        }
    }
    let mut ord = vec![];
    names(&c.order, &mut ord);
    ord.extend(c.setup.iter().cloned());
    for k in &c.kernels {
        assert!(ord.contains(&k.name), "{} not in order", k.name);
    }
    for case in &c.l1_cases {
        for k in &case.run {
            assert!(c.kernel(k).is_some(), "{}: {k}", case.name);
        }
        for key in case.inputs.keys().chain(case.expect.keys()) {
            let b = key.split('[').next().unwrap();
            assert!(c.buffer(b).is_some(), "{}: {key}", case.name);
        }
    }
    assert!(c.modules["verify"].slots.is_empty() && c.modules["runner"].slots.is_empty());
    // spec example agrees with the contract's problem size
    let spec = Spec::load(&fixture("spec.yaml")).unwrap();
    for (k, v) in &spec.problem_size {
        assert_eq!(c.eval(&c.dims[k]).unwrap(), *v as f64, "problem_size {k}");
    }
    assert_eq!(c.eval(&c.dims["n_params"]).unwrap(), 9155.0);
}

#[test]
fn status_and_placement_roundtrip() {
    let dir = std::env::temp_dir().join(format!("tfa_t0_{}", std::process::id()));
    let s = Status {
        modules: [("sim".to_string(), ModuleStatus { cases: vec![CaseStatus { name: "sim_step_t0".into(), layer: "L1".into(), pass: false, last_fail: Some("FAIL x".into()) }] })].into(),
        written_by: WRITER.into(),
        at: 1,
    };
    s.save(&dir.join("status.json")).unwrap();
    let back = Status::load(&dir.join("status.json")).unwrap();
    assert_eq!(back, s);
    assert!(!back.all_pass() && !back.module_pass("sim"));
    let p = vec![
        Placement { id: "cuda-graph-capture".into(), place: Place::Generator("single_graph".into()), note: None },
        Placement { id: "x".into(), place: Place::Slot("integrator".into()), note: Some("menu".into()) },
        Placement { id: "y".into(), place: Place::None, note: Some("no speed effect".into()) },
    ];
    save_placement(&dir.join("p.yaml"), &p).unwrap();
    assert_eq!(load_placement(&dir.join("p.yaml")).unwrap(), p);
    std::fs::write(dir.join("bad.yaml"), "- {id: a, place: lane:x}\n").unwrap();
    assert!(load_placement(&dir.join("bad.yaml")).is_err());
    let v = Vocab::load(&root().join("ontology/cards/vocab.yaml")).unwrap();
    // E2 added parts smallmat/compact, generator release_build, slot solve and the harness list
    assert_eq!(v.parts.len(), 22);
    assert_eq!(v.generator.len(), 8);
    assert_eq!(v.slot_kinds.len(), 12);
    assert_eq!(v.harness.len(), 7);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn hooks_json_points_to_tfa_hook() {
    let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root().join("hooks/hooks.json")).unwrap()).unwrap();
    let pre = &h["hooks"]["PreToolUse"][0];
    for t in ["Edit", "Write", "MultiEdit", "NotebookEdit", "Read", "Grep", "Glob", "Bash"] {
        assert!(pre["matcher"].as_str().unwrap().split('|').any(|m| m == t), "{t}");
    }
    assert_eq!(pre["hooks"][0]["command"], "bash \"${CLAUDE_PLUGIN_ROOT}/hooks/run.sh\" pre-tool-use");
    for ev in ["Stop", "SubagentStop"] {
        assert_eq!(h["hooks"][ev][0]["hooks"][0]["command"], "bash \"${CLAUDE_PLUGIN_ROOT}/hooks/run.sh\" stop", "{ev}");
    }
}
