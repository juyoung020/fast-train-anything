use fta_prof::analyze::{Analysis, HostActivity, IdleGap};
use fta_prof::output::{Bundle, RunInfo};
use fta_prof_model::{Finding, KernelStat, Session};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::Path;

fn keys(v: &Value, out: &mut BTreeSet<String>) {
    match v {
        Value::Object(m) => for (k, x) in m { out.insert(k.clone()); keys(x, out); },
        Value::Array(a) => for x in a { keys(x, out); },
        _ => {}
    }
}

fn rs_text(dir: &Path, out: &mut String) {
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() { rs_text(&p, out); } else if p.extension().is_some_and(|x| x == "rs") { out.push_str(&std::fs::read_to_string(&p).unwrap()); }
    }
}

fn after(p: &str, from: &str) -> String {
    let t = std::fs::read_to_string(p).unwrap();
    t[t.find(from).unwrap()..].to_string()
}

fn bundle() -> Bundle {
    let mut s = Session::default();
    s.kernels.push(KernelStat { name: "k".into(), calls: 1, total_ns: 1000, ..Default::default() });
    s.findings.push(Finding { id: "f".into(), ..Default::default() });
    let mut a = Analysis::default();
    a.steps.median_ns = 1000;
    a.idle_gaps.push(IdleGap { host: vec![HostActivity::default()], ..Default::default() });
    a.findings = s.findings.clone();
    a.critical_path = Some(fta_prof::dag::CriticalPath { top: vec![Default::default()], ..Default::default() });
    a.roofline.push(fta_prof::roofline::RoofPoint { levels: vec![Default::default()], ..Default::default() });
    a.graphs = Some(Default::default());
    a.ops.push(Default::default());
    a.regions.push(Default::default());
    a.zones.push(Default::default());
    a.memory = Some(Default::default());
    a.steps.ranges.push((0, 1000));
    Bundle { session: s, analysis: a, run: RunInfo::default() }
}

#[test]
fn every_emitted_field_has_a_reader() {
    let b = bundle();
    let mut emitted = BTreeSet::new();
    keys(&fta_prof::output::summary(&b), &mut emitted);
    keys(&json!({"analysis": b.analysis, "run": b.run}), &mut emitted);
    keys(&serde_json::to_value(fta_prof::ranks::rank_summary(&b)).unwrap(), &mut emitted);
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let mut readers = String::new();
    rs_text(&Path::new(root).join("harness/src"), &mut readers);
    readers += &after(concat!(env!("CARGO_MANIFEST_DIR"), "/src/output.rs"), "pub fn report_md");
    readers += &after(concat!(env!("CARGO_MANIFEST_DIR"), "/src/ranks.rs"), "pub fn merge");
    let unread: Vec<&String> = emitted.iter().filter(|k| !readers.contains(k.as_str())).collect();
    assert!(unread.is_empty(), "fta-prof fields that no harness code reads and no report shows: {unread:?}");
}
