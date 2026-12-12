//! fta-prof: CLI + analyzer + MCP over the fta-prof collectors.
pub mod analyze;
pub mod contract;
pub mod daemon;
pub mod dag;
pub mod flame;
pub mod perfetto;
pub mod roofline;
pub mod rules2;
pub mod instr;
pub mod ranks;
pub mod stats;
pub mod diff;
pub mod mcp;
pub mod measure;
pub mod output;
pub mod run;
pub mod safety;
pub mod steady;
pub mod techniques;
pub mod whatif;
pub mod symbolize;
pub mod query;
pub mod otlp;
pub mod check;

use fta_prof_model::Session;
use output::{Bundle, RunInfo};

/// Analyze a collected session: kernel table, contract SOL, rules, merge collector findings.
pub fn finalize(mut s: Session, cfg: &analyze::Cfg, contract: Option<&contract::Contract>, mut run: RunInfo) -> Bundle {
    // fill / complete the kernel table from the trace
    for t in s.kernel_totals() {
        match s.kernels.iter_mut().find(|k| k.name == t.name) {
            Some(k) => { if k.calls == 0 { k.calls = t.calls; k.total_ns = t.total_ns; } }
            None => s.kernels.push(t),
        }
    }
    s.kernels.sort_by(|a, b| b.total_ns.cmp(&a.total_ns));
    if let Some(c) = contract {
        // contract SOL against measured ceilings when cached for this GPU, else the spec table
        let ce = roofline::Ceilings::for_session(&s);
        let (bw, tf) = (ce.dram_gbs.unwrap_or(cfg.peak_bw_gbs), ce.fp32_tflops.unwrap_or(cfg.peak_tflops));
        run.notes.extend(c.apply(&mut s.kernels, bw, tf).into_iter().map(|n| format!("contract: {n}")));
        run.sol_table = c.sol_table(&s.kernels);
    }
    let mut a = analyze::analyze(&s, cfg);
    // collector findings: keep ids our rules did not raise (e.g. page-faults, or CPU-side sync waits without a GPU trace); remap technique ids to ontology ids
    let n_cpu = s.cpu.len();
    let mut extra: Vec<_> = s.findings.drain(..).filter(|f| !a.findings.iter().any(|g| g.id == f.id)).map(|mut f| { f.techniques = techniques::for_rule(&f.id); analyze::annotate(&mut f, n_cpu); f }).collect();
    s.findings = a.findings.clone();
    s.findings.append(&mut extra);
    s.findings.sort_by(|x, y| y.severity.partial_cmp(&x.severity).unwrap_or(std::cmp::Ordering::Equal));
    // CPU+GPU dependency DAG: critical path of the measured steps
    if let Some(d) = dag::Dag::build(&s, &a.steps.ranges) {
        if !d.nodes.is_empty() { a.critical_path = Some(d.critical_path(&s, 12)); }
    }
    a.roofline = roofline::points(&s, &roofline::Ceilings::for_session(&s));
    let mut b = Bundle { session: s, analysis: a, run };
    // tighten rule-table gains with the DAG replay where one applies (never raise them)
    if b.analysis.steps.median_ns > 0 && b.analysis.critical_path.is_some() {
        for i in 0..b.session.findings.len() {
            let f = &b.session.findings[i];
            let Some(sc) = whatif::scenario_for(&b, &f.id, &f.where_) else { continue };
            if let Ok(v) = whatif::whatif(&b, &sc) {
                let g = 1.0 - v["new_step_us"].as_f64().unwrap_or(0.0) / v["step_us"].as_f64().unwrap_or(1.0).max(1e-9);
                let f = &mut b.session.findings[i];
                if (0.0..f.expected_gain).contains(&g) { f.expected_gain = (g * 1e4).round() / 1e4; }
            }
        }
    }
    if let Some(c) = contract { c.attribute(&mut b.session.findings); }
    b.analysis.findings = b.session.findings.clone();
    b
}
