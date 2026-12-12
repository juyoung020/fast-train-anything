//! Every technique id a CPU finding suggests must exist in the ontology (`ontology/techniques/<id>.md`).
use fta_cpu_prof::{CpuReport, ThreadBreakdown};

#[test]
fn finding_technique_ids_exist_in_ontology() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ontology/techniques");
    if !dir.is_dir() { eprintln!("SKIP: ontology not found at {}", dir.display()); return; }
    // a report that trips every rule
    let mut t = ThreadBreakdown { tid: 1, samples: 100, ..Default::default() };
    for r in ["lock", "gil", "gpu-sync", "io"] { t.waiting.insert(r.into(), 10); }
    let mut r = CpuReport { samples: 100, runnable_observations: 10, oversubscribed_ticks: 5, page_fault_rate_hz: 1e6, threads: vec![t], ..Default::default() };
    r.category_totals.insert("interpreter".into(), 60);
    r.category_totals.insert("native".into(), 10);
    let f = r.findings();
    let ids: std::collections::BTreeSet<&str> = f.iter().map(|f| f.id.as_str()).collect();
    for want in ["cpu-oversubscription", "lock-contention", "host-sync-in-loop", "data-loader-stall", "python-overhead", "page-faults"] {
        assert!(ids.contains(want), "rule {want} did not fire: {ids:?}");
    }
    let mut missing = vec![];
    for fi in &f {
        assert!(!fi.techniques.is_empty(), "{} has no techniques", fi.id);
        assert!(fi.confidence > 0.0 && !fi.action.is_empty(), "{} lacks confidence/action", fi.id);
        for id in &fi.techniques {
            if !dir.join(format!("{id}.md")).is_file() { missing.push(format!("{} → {id}", fi.id)); }
        }
    }
    assert!(missing.is_empty(), "technique ids not in ontology: {missing:?}");
}
