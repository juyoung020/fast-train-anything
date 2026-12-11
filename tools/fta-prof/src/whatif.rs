//! What-if estimates on the measured steps (Daydream-style, simplified): replay each step's
//! timeline with a change applied and report the new median step time. Runs in milliseconds.
//!
//! Model per step: GPU work is a serial chain of busy intervals separated by idle gaps.
//! - `kernel:<regex>:<scale>` — matching kernels take `scale` x their time; later work shifts left
//!   only if the GPU is the critical path (gaps caused by the host are kept as-is).
//! - `remove:gpu-idle` — idle gaps inside the step vanish (GPU fed perfectly; lower bound).
//! - `remove:sync` — host-sync time inside idle gaps vanishes.
//! - `remove:memcpy` — copies vanish.
//! - `finding:<id>` — apply that finding's expected gain.
use crate::output::Bundle;
use fta_prof_model::GpuEventKind;
use serde_json::{json, Value};

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() { return 0.0; }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

pub fn whatif(b: &Bundle, scenario: &str) -> Result<Value, String> {
    let steps = &b.analysis.steps.ranges;
    let base = b.analysis.steps.median_ns as f64;
    let mut parts: Vec<&str> = scenario.splitn(3, ':').collect();
    while parts.len() < 3 { parts.push(""); }
    let new_ns = match parts.as_slice() {
        ["finding", id, ""] => {
            let i = b.session.findings.iter().position(|f| f.id == *id).ok_or(format!("no finding `{id}` in this profile"))?;
            base * (1.0 - b.analysis.details.get(i).map(|d| d.gain).unwrap_or(0.0))
        }
        ["kernel", re, scale] | ["remove", re @ ("gpu-idle" | "sync" | "memcpy"), scale] => {
            let kind = parts[0];
            let rx = if kind == "kernel" { Some(regex::Regex::new(re).map_err(|e| e.to_string())?) } else { None };
            let scale: f64 = if kind == "kernel" { scale.parse().map_err(|_| format!("bad scale `{scale}`"))? } else { 1.0 };
            // sort once, slice per step (O(events log events + steps log events))
            let mut all: Vec<(u64, u64, f64)> = b.session.gpu.iter().filter(|e| e.kind.is_device_work()).map(|e| {
                let f = match (&e.kind, &rx) {
                    (GpuEventKind::Kernel { name, .. }, Some(r)) if r.is_match(name) => scale,
                    (GpuEventKind::Memcpy { .. }, None) if *re == "memcpy" => 0.0,
                    _ => 1.0,
                };
                (e.start_ns, e.end_ns, f)
            }).collect();
            all.sort_unstable_by_key(|x| x.0);
            let mut all_sync: Vec<(u64, u64)> = b.session.gpu.iter().filter(|e| match &e.kind { GpuEventKind::Sync { .. } => true, GpuEventKind::Api { name } => name.contains("Synchronize") || (name.contains("Memcpy") && !name.contains("Async")), _ => false }).map(|e| (e.start_ns, e.end_ns)).collect();
            all_sync.sort_unstable();
            let slice = |v: &[(u64, u64)], s0: u64, s1: u64| { let i = v.partition_point(|x| x.0 < s0); let j = v.partition_point(|x| x.0 < s1); v[i..j].to_vec() };
            let mut out = vec![];
            for &(s0, s1) in steps {
                let (i, j) = (all.partition_point(|x| x.0 < s0), all.partition_point(|x| x.0 < s1));
                let dev = &all[i..j];
                let syncs = slice(&all_sync, s0, s1);
                // replay: t = virtual GPU clock; a gap before an event is host-caused when the event
                // starts after the previous work ended (we keep it unless removed)
                let mut t = s0 as f64;
                let mut prev_end = s0;
                for &(a, z, f) in dev {
                    let gap = a.saturating_sub(prev_end) as f64;
                    let gap = match *re {
                        "gpu-idle" if kind == "remove" => 0.0,
                        "sync" if kind == "remove" => {
                            let ov: u64 = syncs.iter().map(|s| s.1.min(a).saturating_sub(s.0.max(prev_end))).sum();
                            (gap - ov as f64).max(0.0)
                        }
                        _ => gap,
                    };
                    t += gap + (z - a.max(prev_end).min(z)) as f64 * f;
                    prev_end = prev_end.max(z);
                }
                let tail = s1.saturating_sub(prev_end) as f64;
                let tail = if kind == "remove" && *re == "gpu-idle" { 0.0 } else { tail };
                out.push(t + tail - s0 as f64);
            }
            median(out)
        }
        _ => return Err("scenario: kernel:<regex>:<scale> | remove:gpu-idle | remove:sync | remove:memcpy | finding:<id>".into()),
    };
    Ok(json!({"verdict": "info", "scenario": scenario, "step_us": base / 1e3, "new_step_us": new_ns / 1e3, "speedup": if new_ns > 0.0 { base / new_ns } else { 0.0 },
        "method": "replay of measured step timelines; host-caused gaps kept unless removed (upper bound for GPU-side changes)"}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fta_prof_model::*;
    fn b() -> Bundle {
        let mut s = Session::default();
        for i in 0..10u64 {
            let t = i * 1_000_000;
            s.gpu.push(GpuEvent { kind: GpuEventKind::Nvtx { name: "step".into() }, start_ns: t, end_ns: t + 1_000_000, ..Default::default() });
            s.gpu.push(GpuEvent { kind: GpuEventKind::Kernel { name: "gemm".into(), grid: [1; 3], block: [1; 3], smem_dyn: 0, regs: 0, graph_node: None }, start_ns: t, end_ns: t + 400_000, ..Default::default() });
            s.gpu.push(GpuEvent { kind: GpuEventKind::Api { name: "cudaDeviceSynchronize".into() }, start_ns: t + 400_000, end_ns: t + 600_000, ..Default::default() });
            s.gpu.push(GpuEvent { kind: GpuEventKind::Kernel { name: "relu".into(), grid: [1; 3], block: [1; 3], smem_dyn: 0, regs: 0, graph_node: None }, start_ns: t + 800_000, end_ns: t + 1_000_000, ..Default::default() });
        }
        crate::finalize(s, &crate::analyze::Cfg::for_gpu(""), None, Default::default())
    }
    #[test]
    fn scenarios() {
        let b = b();
        let r = |s: &str| whatif(&b, s).unwrap()["new_step_us"].as_f64().unwrap();
        assert_eq!(r("kernel:gemm:0.5"), 800.0);
        assert_eq!(r("remove:gpu-idle"), 600.0);
        assert_eq!(r("remove:sync"), 800.0);
        assert!(r("finding:gpu-idle") < 1000.0);
        assert!(whatif(&b, "bogus").is_err());
    }
}
