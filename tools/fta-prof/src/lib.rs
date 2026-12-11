//! fta-prof: CLI + analyzer + MCP over the fta-prof collectors.
pub mod analyze;
pub mod contract;
pub mod diff;
pub mod mcp;
pub mod output;
pub mod run;
pub mod steady;
pub mod techniques;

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
        run.notes.extend(c.apply(&mut s.kernels, cfg.peak_bw_gbs, cfg.peak_tflops).into_iter().map(|n| format!("contract: {n}")));
    }
    let a = analyze::analyze(&s, cfg);
    // collector findings: keep ids our rules did not raise (e.g. page-faults, or CPU-side sync waits without a GPU trace); remap technique ids to ontology ids
    let mut extra: Vec<_> = s.findings.drain(..).filter(|f| !a.findings.iter().any(|g| g.id == f.id)).map(|mut f| { f.techniques = techniques::for_rule(&f.id); f }).collect();
    s.findings = a.findings.clone();
    s.findings.append(&mut extra);
    s.findings.sort_by(|x, y| y.severity.partial_cmp(&x.severity).unwrap_or(std::cmp::Ordering::Equal));
    Bundle { session: s, analysis: a, run }
}
