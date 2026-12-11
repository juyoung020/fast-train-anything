//! GPU idle-interval detection per context (≈ device; CUDA uses one primary context per device)
//! and attribution of each gap to the host API call / thread that was running during it.
use fta_prof_model::{Finding, GpuEvent, GpuEventKind, Session};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HostCause { pub name: String, pub thread: Option<u64>, pub start_ns: u64, pub end_ns: u64, pub overlap_ns: u64, pub corr_id: u32 }

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct IdleGap {
    pub ctx: u32,
    pub start_ns: u64,
    pub end_ns: u64,
    /// Host API (or sync) call overlapping the gap the most; if none, the last API that ended before the gap ended.
    pub blame: Option<HostCause>,
    /// API call that launched the work ending the gap.
    pub next_launch: Option<HostCause>,
}
impl IdleGap { pub fn dur_ns(&self) -> u64 { self.end_ns - self.start_ns } }

fn cause(e: &GpuEvent, ov: u64) -> HostCause {
    HostCause { name: e.kind.name(), thread: e.thread, start_ns: e.start_ns, end_ns: e.end_ns, overlap_ns: ov, corr_id: e.corr_id }
}

/// Idle gaps ≥ `min_gap_ns` between device work (kernel/memcpy/memset) on each context,
/// restricted to the span between the first and last device activity of that context.
pub fn idle_gaps(s: &Session, min_gap_ns: u64) -> Vec<IdleGap> {
    let mut per: BTreeMap<u32, Vec<(u64, u64, u32)>> = BTreeMap::new();
    for e in s.gpu.iter().filter(|e| e.kind.is_device_work()) { per.entry(e.ctx).or_default().push((e.start_ns, e.end_ns, e.corr_id)); }
    let mut apis: Vec<&GpuEvent> = s.gpu.iter().filter(|e| matches!(e.kind, GpuEventKind::Api { .. } | GpuEventKind::Sync { .. })).collect();
    apis.sort_by_key(|e| e.start_ns);
    let max_api = apis.iter().map(|e| e.dur_ns()).max().unwrap_or(0);
    let by_corr: std::collections::HashMap<u32, &GpuEvent> = apis.iter().filter(|e| e.corr_id != 0 && matches!(e.kind, GpuEventKind::Api { .. })).map(|e| (e.corr_id, *e)).collect();
    let mut out = Vec::new();
    for (ctx, mut iv) in per {
        iv.sort_unstable();
        let mut end = iv[0].1;
        for &(s0, e0, corr) in &iv[1..] {
            if s0 > end && s0 - end >= min_gap_ns {
                let (gs, ge) = (end, s0);
                // APIs with start in [gs - max_api, ge) may overlap the gap
                let lo = apis.partition_point(|a| a.start_ns + max_api < gs);
                let hi = apis.partition_point(|a| a.start_ns < ge);
                let mut best: Option<(&GpuEvent, u64)> = None;
                for a in &apis[lo..hi] {
                    let ov = a.end_ns.min(ge).saturating_sub(a.start_ns.max(gs));
                    if ov > 0 && best.map_or(true, |(_, b)| ov > b) { best = Some((a, ov)); }
                }
                let blame = match best {
                    Some((a, ov)) => Some(cause(a, ov)),
                    None => apis[..hi].iter().rev().find(|a| a.end_ns <= ge).map(|a| cause(a, 0)),
                };
                let next_launch = by_corr.get(&corr).map(|a| cause(a, 0));
                out.push(IdleGap { ctx, start_ns: gs, end_ns: ge, blame, next_launch });
            }
            end = end.max(e0);
        }
    }
    out
}

/// Aggregate gaps into `gpu-idle` findings grouped by blamed host call (severity = idle / GPU span).
pub fn idle_findings(s: &Session, gaps: &[IdleGap]) -> Vec<Finding> {
    let (mut lo, mut hi) = (u64::MAX, 0);
    for e in s.gpu.iter().filter(|e| e.kind.is_device_work()) { lo = lo.min(e.start_ns); hi = hi.max(e.end_ns); }
    if hi <= lo { return vec![]; }
    let span = (hi - lo) as f64;
    let mut agg: BTreeMap<String, (u64, usize, Option<u64>, u64)> = BTreeMap::new();
    for g in gaps {
        let key = g.blame.as_ref().map(|b| b.name.clone()).unwrap_or_else(|| "(no host API)".into());
        let a = agg.entry(key).or_insert((0, 0, None, 0));
        a.0 += g.dur_ns(); a.1 += 1; a.3 = a.3.max(g.dur_ns());
        if a.2.is_none() { a.2 = g.blame.as_ref().and_then(|b| b.thread); }
    }
    let mut v: Vec<Finding> = agg.into_iter().map(|(name, (tot, n, th, mx))| Finding {
        id: "gpu-idle".into(),
        severity: tot as f64 / span,
        where_: format!("host: {name}{}", th.map(|t| format!(" (thread {t})")).unwrap_or_default()),
        evidence: format!("{n} idle gaps, total {:.3} ms ({:.1}% of GPU span), max {:.3} ms", tot as f64 / 1e6, 100.0 * tot as f64 / span, mx as f64 / 1e6),
        techniques: vec![],
        ..Default::default()
    }).collect();
    v.sort_by(|a, b| b.severity.partial_cmp(&a.severity).unwrap());
    v
}
