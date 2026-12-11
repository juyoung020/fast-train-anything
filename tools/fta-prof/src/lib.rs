//! fta-prof: CLI + analyzer + MCP over the fta-prof collectors.
pub mod analyze;
pub mod contract;
pub mod diff;
pub mod mcp;
pub mod output;
pub mod run;
pub mod steady;
pub mod techniques;
pub mod whatif;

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
    let mut a = a;
    a.details = s.findings.iter().map(|f| analyze::detail(f, s.cpu.len())).collect();
    let mut b = Bundle { session: s, analysis: a, run };
    // tighten rule-table gains with the timeline replay where one applies (never raise them)
    for i in 0..b.session.findings.len() {
        let sc = match b.session.findings[i].id.as_str() { "gpu-idle" => "remove:gpu-idle", "host-sync-in-loop" => "remove:sync", "h2d-in-step" | "memcpy-pageable" => "remove:memcpy", _ => continue };
        if b.analysis.steps.median_ns == 0 { continue; }
        if let Ok(v) = whatif::whatif(&b, sc) {
            let g = 1.0 - v["new_step_us"].as_f64().unwrap_or(0.0) / v["step_us"].as_f64().unwrap_or(1.0).max(1e-9);
            let d = &mut b.analysis.details[i];
            if g >= 0.0 && g < d.gain { d.gain = (g * 1e4).round() / 1e4; d.expected_speedup = ((1.0 / (1.0 - d.gain)) * 100.0).round() / 100.0; }
        }
    }
    b
}
