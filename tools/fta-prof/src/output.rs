//! Output files: session.json (+ session.bin fast binary copy), summary.json (<= 8 KB), report.md, trace.json.
use crate::analyze::{Analysis, IdleGap};
use fta_prof_model::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

pub const SUMMARY_MAX: usize = 8 * 1024;

/// Measurement facts recorded by `run`/`attach`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RunInfo {
    pub mode: String,
    pub wall_s: f64,
    pub budget_s: f64,
    pub stop: String,
    pub exit_code: Option<i32>,
    pub collectors: Vec<String>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Bundle {
    pub session: Session,
    pub analysis: Analysis,
    pub run: RunInfo,
}

pub fn save(dir: &Path, b: &Bundle) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let w = |name: &str, f: &dyn Fn(&mut BufWriter<std::fs::File>) -> Result<(), String>| -> Result<(), String> {
        let mut out = BufWriter::new(std::fs::File::create(dir.join(name)).map_err(|e| format!("{name}: {e}"))?);
        f(&mut out)?;
        out.flush().map_err(|e| e.to_string())
    };
    w("session.json", &|o| serde_json::to_writer(o, &b.session).map_err(|e| e.to_string()))?;
    w("session.bin", &|o| bincode::serialize_into(o, &b.session).map_err(|e| e.to_string()))?;
    w("analysis.json", &|o| serde_json::to_writer(o, &json!({"analysis": b.analysis, "run": b.run})).map_err(|e| e.to_string()))?;
    w("trace.json", &|o| serde_json::to_writer(o, &chrome_trace(b)).map_err(|e| e.to_string()))?;
    w("summary.json", &|o| serde_json::to_writer_pretty(o, &summary(b)).map_err(|e| e.to_string()))?;
    std::fs::write(dir.join("report.md"), report_md(b)).map_err(|e| e.to_string())
}

/// Load a session: binary copy when present and newer, else streaming JSON.
pub fn load_session(dir: &Path) -> Result<Session, String> {
    let bin = dir.join("session.bin");
    let js = dir.join("session.json");
    let mt = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    if bin.exists() && (mt(&bin) >= mt(&js)) {
        if let Ok(s) = bincode::deserialize_from(BufReader::new(std::fs::File::open(&bin).map_err(|e| e.to_string())?)) {
            return Ok(s);
        }
    }
    let f = std::fs::File::open(&js).map_err(|e| format!("{}: {e}", js.display()))?;
    serde_json::from_reader(BufReader::with_capacity(1 << 20, f)).map_err(|e| format!("{}: {e}", js.display()))
}

pub fn load_run(dir: &Path) -> RunInfo {
    std::fs::read(dir.join("analysis.json")).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).and_then(|v| serde_json::from_value(v["run"].clone()).ok()).unwrap_or_default()
}

/// Chrome trace: the model's writer + our idle-gap overlay (critical path) + step markers.
pub fn chrome_trace(b: &Bundle) -> Value {
    let mut t = b.session.to_chrome_trace();
    let t0 = b.session.t0();
    let us = |ns: u64| ns.saturating_sub(t0) as f64 / 1000.0;
    if let Some(ev) = t["traceEvents"].as_array_mut() {
        ev.push(json!({"ph":"M","pid":4,"name":"process_name","args":{"name":"fta-prof analysis"}}));
        ev.push(json!({"ph":"M","pid":4,"tid":1,"name":"thread_name","args":{"name":"steps"}}));
        ev.push(json!({"ph":"M","pid":4,"tid":2,"name":"thread_name","args":{"name":"GPU idle (critical path)"}}));
        for (i, r) in b.analysis.steps.ranges.iter().enumerate() {
            ev.push(json!({"ph":"X","name":format!("step {i}"),"cat":"step","pid":4,"tid":1,"ts":us(r.0),"dur":(r.1-r.0) as f64/1000.0}));
        }
        for g in &b.analysis.idle_gaps {
            ev.push(json!({"ph":"X","name":"GPU idle","cat":"idle","pid":4,"tid":2,"ts":us(g.start_ns),"dur":g.dur_ns as f64/1000.0,
                "args":{"prev_api":g.prev_api,"apis":g.apis_in_gap,"host":g.host.iter().map(|h| format!("t{} {} {} x{}", h.thread, h.state, h.top, h.samples)).collect::<Vec<_>>()}}));
        }
    }
    t
}

fn gap_json(g: &IdleGap) -> Value {
    json!({"start_us": g.start_ns as f64 / 1e3, "dur_us": g.dur_ns as f64 / 1e3, "prev_api": g.prev_api, "apis": g.apis_in_gap,
        "host": g.host.iter().take(2).map(|h| format!("t{} {} {}", h.thread, h.state, clip(&h.top, 90))).collect::<Vec<_>>()})
}
pub fn clip(s: &str, n: usize) -> String {
    if s.len() <= n { return s.into(); }
    let mut i = n;
    while !s.is_char_boundary(i) { i -= 1; }
    format!("{}…", &s[..i])
}

pub fn verdict(b: &Bundle) -> &'static str {
    match b.session.findings.first().map(|f| f.severity).unwrap_or(0.0) {
        x if x >= 0.2 => "bottleneck",
        x if x >= 0.05 => "minor",
        _ => "clean",
    }
}

/// Agent-facing summary, guaranteed <= 8 KB.
pub fn summary(b: &Bundle) -> Value {
    let a = &b.analysis;
    let extra = |gaps: usize| json!({
        "verdict": verdict(b),
        "measurement": {"mode": b.run.mode, "wall_s": b.run.wall_s, "budget_s": b.run.budget_s, "stop": b.run.stop, "overhead_pct": b.session.meta.overhead_pct, "collectors": b.run.collectors},
        "breakdown_pct": a.breakdown,
        "steps": {"source": a.steps.source, "count": a.steps.count, "median_us": a.steps.median_ns as f64 / 1e3, "gpu_busy_pct": 100.0 * a.gpu_busy_ns as f64 / a.steps.window_ns.max(1) as f64},
        "idle_gaps": a.idle_gaps.iter().take(gaps).map(gap_json).collect::<Vec<_>>(),
    });
    for gaps in [3usize, 1, 0] {
        let e = extra(gaps);
        let used = serde_json::to_vec(&e).map(|v| v.len()).unwrap_or(0) + 64;
        if used >= SUMMARY_MAX { continue; }
        // per-finding confidence / expected gain / action: ~90 B each beyond the model summary
        let det_cost = b.analysis.details.len().min(20) * 300;
        let mut s = b.session.summary(SUMMARY_MAX.saturating_sub(used + det_cost));
        if let Some(fs) = s["findings"].as_array_mut() {
            for (f, d) in fs.iter_mut().zip(&b.analysis.details) {
                f["confidence"] = json!(d.confidence);
                f["expected_gain_pct"] = json!((d.gain * 1000.0).round() / 10.0);
                f["expected_speedup"] = json!(d.expected_speedup);
                f["action"] = json!(clip(&d.action, 200));
            }
        }
        if let (Some(o), Some(x)) = (s.as_object_mut(), e.as_object()) {
            for (k, v) in x { o.insert(k.clone(), v.clone()); }
        }
        if serde_json::to_vec(&s).map(|v| v.len()).unwrap_or(usize::MAX) <= SUMMARY_MAX { return s; }
    }
    json!({"verdict": verdict(b), "truncated": true})
}

pub fn report_md(b: &Bundle) -> String {
    let s = &b.session;
    let a = &b.analysis;
    let mut o = String::new();
    o += &format!("# fta-prof report\n\n`{}`\n\n", s.meta.cmd.join(" "));
    o += &format!("- GPU: {} sm_{}{} driver {} CUDA {}\n", s.meta.gpu_name, s.meta.sm.0, s.meta.sm.1, s.meta.driver, s.meta.cuda);
    o += &format!("- Measurement: mode {}, wall {:.2} s of budget {:.0} s, stop: {}, profiler overhead {}\n", b.run.mode, b.run.wall_s, b.run.budget_s, b.run.stop,
        s.meta.overhead_pct.map(|x| format!("{x:.1}%")).unwrap_or("n/a".into()));
    o += &format!("- Collectors: {}\n", b.run.collectors.join(", "));
    for n in &b.run.notes { o += &format!("- note: {n}\n"); }
    o += &format!("- Steps: {} ({}), median {:.1} us, GPU busy {:.1}% of step time\n", a.steps.count, a.steps.source, a.steps.median_ns as f64 / 1e3, 100.0 * a.gpu_busy_ns as f64 / a.steps.window_ns.max(1) as f64);
    let bd = &a.breakdown;
    o += &format!("- Step breakdown: compute {:.1}%, copy (not overlapped) {:.1}%, copy overlapped {:.1}%, GPU idle {:.1}%, host sync {:.1}%\n", bd.compute_pct, bd.copy_only_pct, bd.copy_overlapped_pct, bd.gpu_idle_pct, bd.host_sync_pct);
    o += &format!("- Verdict: **{}**\n\n## Findings (severity = fraction of step time)\n\n| # | id | severity | conf | est. gain | where | evidence | action | techniques |\n|---|---|---|---|---|---|---|---|---|\n", verdict(b));
    for (i, f) in s.findings.iter().enumerate() {
        let d = a.details.get(i);
        o += &format!("| {} | {} | {:.1}% | {} | {} | {} | {} | {} | {} |\n", i + 1, f.id, f.severity * 100.0, d.map(|d| format!("{:.2}", d.confidence)).unwrap_or_default(),
            d.map(|d| format!("{:.1}% (x{:.2})", d.gain * 100.0, d.expected_speedup)).unwrap_or_default(),
            clip(&f.where_, 100).replace('|', "\\|"), clip(&f.evidence, 300).replace('|', "\\|"), d.map(|d| d.action.as_str()).unwrap_or(""), f.techniques.join(", "));
    }
    if s.findings.is_empty() { o += "| - | none | | | | |\n"; }
    o += "\n(est. gain = upper bound of step time removed; check with `fta-prof whatif <dir> finding:<id>`)\n\n## Top kernels\n\n| kernel | calls | total us | avg us | SOL |\n|---|---|---|---|---|\n";
    let mut ks = if s.kernels.is_empty() { s.kernel_totals() } else { s.kernels.clone() };
    ks.sort_by(|x, y| y.total_ns.cmp(&x.total_ns));
    for k in ks.iter().take(15) {
        let sol = k.sol.as_ref().map(|x| format!("{} bw {:.0}% flops {:.0}%", x.bound, x.achieved_bw_pct, x.achieved_flops_pct)).unwrap_or_default();
        o += &format!("| {} | {} | {:.1} | {:.2} | {} |\n", clip(&k.name, 80).replace('|', "\\|"), k.calls, k.total_ns as f64 / 1e3, k.total_ns as f64 / 1e3 / k.calls.max(1) as f64, sol);
    }
    o += "\n## GPU idle gaps — what the host was doing (CPU+GPU critical path)\n\n";
    let origin = a.steps.ranges.first().map(|r| r.0).unwrap_or_else(|| s.t0());
    for g in a.idle_gaps.iter().take(10) {
        o += &format!("- **{:.1} us** at +{:.1} us; previous API: {}; APIs during gap: {}\n", g.dur_ns as f64 / 1e3, g.start_ns.saturating_sub(origin) as f64 / 1e3, g.prev_api.as_deref().unwrap_or("-"), if g.apis_in_gap.is_empty() { "-".into() } else { g.apis_in_gap.join(", ") });
        for h in &g.host { o += &format!("  - thread {} {} `{}` ({} samples)\n", h.thread, h.state, h.top, h.samples); }
    }
    if a.idle_gaps.is_empty() { o += "(none)\n"; }
    o += "\nFiles: session.json / session.bin (full), summary.json (agent), trace.json (open in ui.perfetto.dev or chrome://tracing).\n";
    o
}
