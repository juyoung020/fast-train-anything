//! What-if estimates (Daydream-style): replay the CPU+GPU dependency DAG of the measured steps
//! (`dag`) with a change applied and scale the measured median step time by
//! replayed(changed) / replayed(unchanged). Runs in milliseconds.
//!
//! Scenarios:
//! - `kernel:<regex>:<scale>` — matching kernels take `scale` x their time
//! - `api:<regex>:<scale>` — matching CUDA API calls take `scale` x their own (non-waiting) time
//! - `cpu:<scale>` — host work between CUDA calls takes `scale` x its time
//! - `memcpy:<scale>` — copies take `scale` x their time
//! - `remove:gpu-idle` — device work never waits for its launch and the host never waits for the
//!   device (perfectly fed GPU): the step becomes max(host-only time, device-only time); lower bound
//! - `remove:sync` — blocking API calls do not wait for device work
//! - `remove:memcpy` — copies take no time
//! - `finding:<id>` — the scenario that removes that finding (falls back to its expected gain)
use crate::dag::{Change, Dag};
use crate::output::Bundle;
use fta_prof_model::GpuEventKind;
use serde_json::{json, Value};

const HELP: &str = "scenario: kernel:<regex>:<scale> | api:<regex>:<scale> | cpu:<scale> | memcpy:<scale> | remove:gpu-idle | remove:sync | remove:memcpy | finding:<id>";

fn rx(r: &str) -> Result<regex::Regex, String> { regex::Regex::new(r).map_err(|e| e.to_string()) }
fn num(x: &str) -> Result<f64, String> { x.parse::<f64>().ok().filter(|v| *v >= 0.0).ok_or(format!("bad scale `{x}`")) }

/// Parse a scenario into a DAG change (finding scenarios are resolved by the caller).
pub fn parse(sc: &str) -> Result<Change, String> {
    let (head, rest) = sc.split_once(':').ok_or(HELP)?;
    let mut c = Change::default();
    match head {
        "kernel" | "api" => {
            let (r, s) = rest.rsplit_once(':').ok_or(HELP)?;
            let v = Some((rx(r)?, num(s)?));
            if head == "kernel" { c.kernel = v } else { c.api = v }
        }
        "cpu" => c.cpu_scale = Some(num(rest)?),
        "memcpy" => c.memcpy_scale = Some(num(rest)?),
        "remove" => match rest {
            // the GPU never waits for the host and the host never waits for the GPU: step = max(host-only, device-only)
            "gpu-idle" => { c.no_launch_wait = true; c.no_sync = true; }
            "sync" => c.no_sync = true,
            "memcpy" => c.memcpy_scale = Some(0.0),
            _ => return Err(HELP.into()),
        },
        _ => return Err(HELP.into()),
    }
    Ok(c)
}

/// The scenario that removes a finding, when one can be expressed on the DAG.
pub fn scenario_for(b: &Bundle, id: &str, where_: &str) -> Option<String> {
    let kernel = |scale: f64| b.session.gpu.iter().any(|e| matches!(&e.kind, GpuEventKind::Kernel { name, .. } if name == where_)).then(|| format!("kernel:^{}$:{scale}", regex::escape(where_)));
    let rec = crate::analyze::rule_meta(id).0;
    match id {
        "gpu-idle" => Some("remove:gpu-idle".into()),
        "host-sync-in-loop" => Some("remove:sync".into()),
        "h2d-in-step" | "memcpy-pageable" => Some("remove:memcpy".into()),
        "small-kernel-launch-bound" => Some("api:(?i)launch:0.1".into()),
        "python-overhead" | "lock-contention" | "data-loader-stall" | "cpu-oversubscription" => Some(format!("cpu:{}", 1.0 - rec)),
        "low-occupancy" | "register-spill" | "bank-conflict" | "uncoalesced" | "dram-bound" | "compute-bound" | "latency-bound" | "tail-effect" => kernel(1.0 - rec),
        _ => None,
    }
}

pub fn whatif(b: &Bundle, scenario: &str) -> Result<Value, String> {
    let base = b.analysis.steps.median_ns as f64;
    if let Some(id) = scenario.strip_prefix("finding:") {
        let f = b.session.findings.iter().find(|f| f.id == id).ok_or(format!("no finding `{id}` in this profile"))?;
        if let Some(sc) = scenario_for(b, id, &f.where_) {
            if let Ok(mut v) = whatif(b, &sc) { v["scenario"] = json!(scenario); v["replayed_as"] = json!(sc); return Ok(v); }
        }
        let new_ns = base * (1.0 - f.expected_gain);
        return Ok(json!({"verdict": "info", "scenario": scenario, "step_us": base / 1e3, "new_step_us": new_ns / 1e3, "speedup": if new_ns > 0.0 { base / new_ns } else { 0.0 },
            "method": "rule table expected gain (no DAG scenario for this finding)"}));
    }
    let c = parse(scenario)?;
    let dag = Dag::build(&b.session, &b.analysis.steps.ranges).ok_or("no step window with GPU/API events to replay")?;
    if dag.nodes.is_empty() { return Err("no CUDA API / device events inside the steps".into()); }
    let s0 = dag.span(&Change::default());
    let s1 = dag.span(&c);
    let new_ns = if s0 > 0.0 { base * s1 / s0 } else { base };
    let window = (dag.w1 - dag.w0) as f64;
    Ok(json!({"verdict": "info", "scenario": scenario, "step_us": base / 1e3, "new_step_us": (new_ns / 1e3 * 1000.0).round() / 1000.0,
        "speedup": if new_ns > 0.0 { (base / new_ns * 1000.0).round() / 1000.0 } else { 0.0 },
        "replay": {"nodes": dag.nodes.len(), "steps": dag.steps, "linked_ops": dag.linked_ops, "unlinked_ops": dag.unlinked_ops,
            "measured_us": window / 1e3, "unchanged_us": s0 / 1e3, "changed_us": s1 / 1e3, "model_error_pct": ((s0 - window).abs() / window.max(1.0) * 1000.0).round() / 10.0},
        "method": "dependency-DAG replay (thread order, stream order, launch->op, sync waits) of the measured steps; unknown cross-stream event waits are not modelled"}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fta_prof_model::*;
    fn b() -> Bundle {
        let mut s = Session::default();
        let api = |name: &str, a: u64, z: u64, corr: u32| GpuEvent { kind: GpuEventKind::Api { name: name.into() }, start_ns: a, end_ns: z, corr_id: corr, thread: Some(1), ..Default::default() };
        let k = |name: &str, a: u64, z: u64, corr: u32| GpuEvent { kind: GpuEventKind::Kernel { name: name.into(), grid: [1; 3], block: [1; 3], smem_dyn: 0, regs: 0, graph_node: None }, start_ns: a, end_ns: z, stream: 7, corr_id: corr, ..Default::default() };
        for i in 0..10u64 {
            let t = i * 1_000_000;
            let c = (i * 10) as u32 + 1;
            s.gpu.push(GpuEvent { kind: GpuEventKind::Nvtx { name: "step".into() }, start_ns: t, end_ns: t + 1_000_000, ..Default::default() });
            s.gpu.push(api("cudaLaunchKernel", t, t + 5_000, c));
            s.gpu.push(k("gemm", t + 10_000, t + 400_000, c));
            s.gpu.push(api("cudaDeviceSynchronize", t + 5_000, t + 402_000, c + 1));
            s.gpu.push(api("cudaLaunchKernel", t + 790_000, t + 795_000, c + 2));
            s.gpu.push(k("relu", t + 800_000, t + 1_000_000, c + 2));
        }
        crate::finalize(s, &crate::analyze::Cfg::for_gpu(""), None, Default::default())
    }
    #[test]
    fn scenarios() {
        let b = b();
        let r = |s: &str| whatif(&b, s).unwrap()["new_step_us"].as_f64().unwrap();
        assert_eq!(b.analysis.steps.median_ns, 1_000_000);
        assert!((r("kernel:gemm:0.5") - 805.0).abs() < 1.0, "{}", r("kernel:gemm:0.5"));
        assert!(r("remove:sync") < 700.0);
        assert!(r("remove:gpu-idle") <= r("remove:sync") + 1.0);
        assert!((r("kernel:nothing:0.5") - 1000.0).abs() < 0.01);
        assert!(r("cpu:0.5") < 810.0);
        assert!(whatif(&b, "finding:gpu-idle").unwrap()["new_step_us"].as_f64().unwrap() < 1000.0);
        assert!(whatif(&b, "bogus").is_err());
        assert!(whatif(&b, "kernel:(:0.5").is_err());
    }
}
