//! Implementation-overhead gap: end measurement (fta-prof `summary.json`) vs the design lower bound
//! of every contract kernel (`.tfa/sol.json`), classified per kernel and for the step, with a measured
//! target and the technique menu that closes that class of gap. Written to `.tfa/gap.json`; the flow
//! hands each module its rows as repair items.
//!
//! Per kernel (µs per training step): measured = Σ time of device kernels that belong to the contract
//! kernel (`<name>`, `<name>_kernel`, `k_<name>`, `<name>_<part>_kernel`), bound = sol `min_time_us`.
//! Class (first that applies):
//! - `roofline`        achieved DRAM or FLOP ≥ 60 % of peak: only fewer bytes/FLOPs help
//! - `under-occupied`  < 0.5 waves (fta-prof tail-effect) or one block: most SMs idle
//! - `launch-latency`  per-launch time ≤ 4× graph-node latency and ≥ 8 launches/step: launch count dominates
//! - `serial-latency`  otherwise: a long dependent chain inside the kernel (serial loops, block-wide syncs)
//! Step: idle = step − Σ kernel time (host gaps, syncs, graph boundaries), eager launches, host sync %.
use crate::contract_types::Contract;
use crate::util::Res;
use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use std::path::Path;

fn idents(h: &str) -> impl Iterator<Item = &str> {
    h.split(|c: char| !(c.is_alphanumeric() || c == '_')).filter(|t| !t.is_empty())
}

/// The contract kernel a measured device-kernel name belongs to (longest name wins).
pub fn owner<'a>(names: &'a [String], measured: &str) -> Option<&'a String> {
    let head = measured.split('(').next().unwrap_or(measured);
    names.iter().filter(|n| idents(head).any(|id| {
        let id = id.strip_prefix("k_").unwrap_or(id);
        let (id, decorated) = match id.strip_suffix("_kernel").or_else(|| id.strip_suffix("Kernel")).or_else(|| id.strip_suffix("_k")) { Some(x) => (x, true), None => (id, false) };
        id == n.as_str() || decorated && id.strip_prefix(n.as_str()).is_some_and(|r| r.starts_with('_'))
    })).max_by_key(|n| n.len())
}

pub fn menu(class: &str) -> Vec<&'static str> {
    match class {
        "under-occupied" => vec![
            "spread the work over >= 1 wave: grid = SMs x blocks/SM (one warp or thread per row/param/env, not one block for everything)",
            "split reductions across blocks: per-block partials + a last-block-done (threadfence/atomic counter) or a tiny second pass, deterministic order kept",
            "warp-per-row / warp-shuffle reductions instead of block-serial loops",
            "if the problem is truly tiny: fuse this kernel into its neighbour so the idle SMs cost one launch, not two",
        ],
        "launch-latency" => vec![
            "fold the repeat loop into the kernel (persistent kernel looping over t / minibatches, grid-sync or block-local loop) so N launches become 1",
            "fuse adjacent launches of the same step (producer->consumer kept in smem/registers)",
            "capture the whole iteration in one CUDA Graph (no eager launches, no host syncs inside)",
        ],
        "serial-latency" => vec![
            "remove serial loops over independent items: map them to threads/warps",
            "cut block-wide __syncthreads chains: warp-level primitives, register tiles, fewer dependent stages",
            "keep operands on-chip (weights in smem once per launch, activations in registers)",
            "use the fta-core fused MLP / reduce / AdamW parts instead of hand loops; fix the part if it is the weak one",
            "remove register spills (launch_bounds, smaller tiles)",
        ],
        "roofline" => vec![
            "move fewer bytes: keep intermediates on-chip, fuse producer/consumer, lower precision where verify allows",
            "fewer FLOPs: reuse, bf16 tensor cores",
        ],
        _ => vec![],
    }
}

fn step_menu() -> Vec<&'static str> {
    vec![
        "capture the whole iteration in one CUDA Graph and launch it once per step (no eager launches)",
        "remove host syncs / pageable memcpys from the step (pinned buffers, async copies on the aux stream)",
        "persistent kernel for long repeat loops (rollout, minibatch update) when launches dominate",
    ]
}

/// Pure core.
pub fn analyze(summary: &J, sol: &J, launches: &BTreeMap<String, f64>, kernel_module: &BTreeMap<String, String>, step_us: f64) -> J {
    let names: Vec<String> = launches.keys().cloned().collect();
    let launch_us = sol["design"]["launch_us"].as_f64().or_else(|| sol["latency"]["launch_us"].as_f64()).unwrap_or(1.0);
    // device kernels -> contract kernels
    let mut meas: BTreeMap<String, (f64, f64, Vec<String>)> = BTreeMap::new(); // total_us, calls, device names
    let mut unowned_us = 0.0;
    // every kernel (session.json) when the flow attached it, else the summary's top list
    let all = summary["kernels_all"].as_array().or(summary["top_kernels"].as_array());
    for k in all.into_iter().flatten() {
        let n = k["name"].as_str().unwrap_or("");
        let t = k["total_us"].as_f64().or_else(|| k["total_ns"].as_f64().map(|x| x / 1e3)).unwrap_or(0.0);
        let c = k["calls"].as_f64().unwrap_or(0.0);
        match owner(&names, n) {
            Some(o) => {
                let e = meas.entry(o.clone()).or_default();
                e.0 += t;
                if c > e.1 { e.1 = c; } // sub-kernels of one launch share the call count
                e.2.push(n.split('(').next().unwrap_or(n).to_string());
            }
            None => unowned_us += t,
        }
    }
    // steps in the trace: calls / contract launches per step, median over measured kernels
    let mut ns: Vec<f64> = meas.iter().filter_map(|(k, v)| launches.get(k).filter(|l| **l > 0.0).map(|l| v.1 / l)).collect();
    ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n_steps = ns.get(ns.len() / 2).copied().unwrap_or(1.0).max(1.0);
    // waves / spills from fta-prof findings
    let mut waves: BTreeMap<String, f64> = BTreeMap::new();
    let mut spill: BTreeMap<String, String> = BTreeMap::new();
    for f in summary["findings_all"].as_array().or(summary["findings"].as_array()).into_iter().flatten() {
        let w = f["where"].as_str().or(f["where_"].as_str()).unwrap_or("");
        let Some(o) = owner(&names, w) else { continue };
        let ev = f["evidence"].as_str().unwrap_or("");
        match f["id"].as_str() {
            Some("tail-effect") => {
                if let Some(x) = ev.split(" waves").next().and_then(|s| s.trim().parse::<f64>().ok()) {
                    let e = waves.entry(o.clone()).or_insert(x);
                    *e = e.min(x);
                }
            }
            Some("register-spill") => { spill.insert(o.clone(), ev.to_string()); }
            _ => {}
        }
    }
    let sol_row = |k: &str| summary["sol_table"].as_array().and_then(|a| a.iter().find(|r| r["kernel"] == k)).cloned().unwrap_or(J::Null);
    let mut rows = vec![];
    let mut kernel_sum = 0.0;
    for b in sol["kernels"].as_array().into_iter().flatten() {
        let k = b["kernel"].as_str().unwrap_or("").to_string();
        let bound = b["min_time_us"].as_f64().unwrap_or(0.0);
        let lps = launches.get(&k).copied().unwrap_or(0.0);
        let Some((t, calls, dev)) = meas.get(&k) else {
            rows.push(json!({"kernel": k, "module": kernel_module.get(&k), "class": "not-measured", "bound_us": bound}));
            continue;
        };
        let us = t / n_steps;
        kernel_sum += us;
        let per_launch = t / calls.max(1.0);
        let sr = sol_row(&k);
        let roof = sr["bw_pct"].as_f64().unwrap_or(0.0).max(sr["flops_pct"].as_f64().unwrap_or(0.0));
        let w = waves.get(&k).copied();
        let class = if roof >= 60.0 {
            "roofline"
        } else if w.is_some_and(|w| w < 0.5) {
            "under-occupied"
        } else if per_launch <= 4.0 * launch_us && lps >= 8.0 {
            "launch-latency"
        } else {
            "serial-latency"
        };
        let gap = (us - bound).max(0.0);
        let mut tech = menu(class);
        if lps >= 8.0 && class != "launch-latency" { tech.extend(menu("launch-latency").into_iter().take(1)); }
        rows.push(json!({
            "kernel": k, "module": kernel_module.get(&k), "device_kernels": dev, "class": class,
            "measured_us_per_step": us, "bound_us": bound, "gap_us": gap, "gap_x": if bound > 0.0 { us / bound } else { 0.0 },
            "launches_per_step": calls / n_steps, "contract_launches_per_step": lps, "us_per_launch": per_launch,
            "launch_floor_us": launch_us, "waves": w, "spill": spill.get(&k), "dram_pct": sr["bw_pct"], "flop_pct": sr["flops_pct"],
            "target_us": bound.max(us * 0.5).min(us),
            "techniques": tech,
        }));
    }
    rows.sort_by(|a, b| b["gap_us"].as_f64().unwrap_or(-1.0).partial_cmp(&a["gap_us"].as_f64().unwrap_or(-1.0)).unwrap());
    let design_us = sol["design_min_step_s"].as_f64().unwrap_or(0.0) * 1e6;
    let ideal_us = sol["ideal"]["min_step_s"].as_f64().unwrap_or(0.0) * 1e6;
    let idle = (step_us - kernel_sum - unowned_us / n_steps).max(0.0);
    let g = &summary["graphs"];
    let eager = g["eager_launches_per_step"].as_f64().unwrap_or(0.0);
    let host_sync = summary["breakdown_pct"]["host_sync_pct"].as_f64().unwrap_or(0.0);
    let mut step_class = vec![];
    if eager > 1.5 { step_class.push("graph-incomplete"); } // one eager step-control launch is fine
    if host_sync > 5.0 { step_class.push("host-sync"); }
    if idle > 0.1 * step_us { step_class.push("gpu-idle"); }
    let memcpy_us = summary["gpu"]["by_kind"]["memcpy"]["total_us"].as_f64().unwrap_or(0.0) / n_steps;
    if memcpy_us > 0.05 * step_us { step_class.push("memcpy"); }
    json!({
        "step_us": step_us, "design_us": design_us, "ideal_us": ideal_us,
        "x_over_design": if design_us > 0.0 { step_us / design_us } else { 0.0 },
        "kernel_sum_us": kernel_sum, "unattributed_kernel_us": unowned_us / n_steps, "idle_us": idle,
        "steps_in_trace": n_steps,
        "step": {"classes": step_class, "eager_launches_per_step": eager, "graph_launches": g["launches"], "kernels_per_graph_launch": g["avg_kernels_per_launch"],
                 "host_sync_pct": host_sync, "memcpy_us_per_step": memcpy_us, "techniques": if step_class.is_empty() { vec![] } else { step_menu() }},
        "kernels": rows,
        "rule": "gap = measured - design bound per kernel (us per training step); target_us = max(bound, measured/2) for the next round; keep a change only if the end measurement is faster and verify passes",
    })
}

/// `.tfa/gap.json` from a prof dir, `.tfa/sol.json`, the contract and the runner's step time.
pub fn write(project: &Path, prof: &Path, step_us: f64, out: &Path) -> Res<J> {
    let mut summary: J = serde_json::from_str(&std::fs::read_to_string(prof.join("summary.json")).map_err(|e| format!("{}: {e}", prof.display()))?).map_err(|e| e.to_string())?;
    let rd = |f: &str| std::fs::read_to_string(prof.join(f)).ok().and_then(|t| serde_json::from_str::<J>(&t).ok()).unwrap_or(J::Null);
    // summary.json keeps the top 3 kernels/findings; the full lists live in session.json / analysis.json
    let ses = rd("session.json");
    if let Some(k) = ses["kernels"].as_array() {
        summary["kernels_all"] = J::Array(k.iter().map(|k| json!({"name": k["name"], "calls": k["calls"], "total_ns": k["total_ns"]})).collect());
    }
    let an = rd("analysis.json");
    if an["analysis"]["findings"].is_array() {
        summary["findings_all"] = an["analysis"]["findings"].clone();
    }
    let sol: J = serde_json::from_str(&std::fs::read_to_string(project.join(".tfa/sol.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let c = Contract::load(&project.join("native/contract.yaml"))?;
    let l = crate::sol::launches(&c)?;
    let km: BTreeMap<String, String> = c.kernels.iter().map(|k| (k.name.clone(), k.module.clone())).collect();
    let g = analyze(&summary, &sol, &l, &km, step_us);
    crate::util::write_json(out, &g)?;
    Ok(g)
}

/// Repair items per module from a gap analysis (only kernels whose gap is >= 3 % of the step).
pub fn items(g: &J) -> BTreeMap<String, String> {
    let step = g["step_us"].as_f64().unwrap_or(1.0);
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for r in g["kernels"].as_array().into_iter().flatten() {
        let gap = r["gap_us"].as_f64().unwrap_or(0.0);
        if gap < 0.03 * step { continue; }
        let m = r["module"].as_str().unwrap_or("runner").to_string();
        out.entry(m).or_default().push(format!(
            "- {k} [{c}]: measured {us:.1} us/step ({lps:.0} launches x {pl:.2} us; device kernels {dev}) vs design bound {b:.1} us -> gap {gap:.1} us ({gx:.0}x){w}{s}. Target this round: <= {t:.1} us/step (bound {b:.1}). Techniques: {tech}",
            k = r["kernel"].as_str().unwrap_or(""), c = r["class"].as_str().unwrap_or(""), us = r["measured_us_per_step"].as_f64().unwrap_or(0.0),
            lps = r["launches_per_step"].as_f64().unwrap_or(0.0), pl = r["us_per_launch"].as_f64().unwrap_or(0.0),
            dev = r["device_kernels"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(", ")).unwrap_or_default(),
            b = r["bound_us"].as_f64().unwrap_or(0.0), gx = r["gap_x"].as_f64().unwrap_or(0.0),
            w = r["waves"].as_f64().map(|w| format!(", {w:.2} waves")).unwrap_or_default(),
            s = r["spill"].as_str().map(|s| format!(", spills: {s}")).unwrap_or_default(),
            t = r["target_us"].as_f64().unwrap_or(0.0),
            tech = r["techniques"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join("; ")).unwrap_or_default()));
    }
    let head = format!("Measured by the harness: step {:.1} us vs design bound {:.1} us ({:.1}x), ideal {:.1} us; kernel time {:.1} us/step, idle {:.1} us/step.\n",
        step, g["design_us"].as_f64().unwrap_or(0.0), g["x_over_design"].as_f64().unwrap_or(0.0), g["ideal_us"].as_f64().unwrap_or(0.0), g["kernel_sum_us"].as_f64().unwrap_or(0.0), g["idle_us"].as_f64().unwrap_or(0.0));
    out.into_iter().map(|(m, v)| (m, format!("{head}Your kernels, largest gap first:\n{}", v.join("\n")))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn owner_names() {
        let n: Vec<String> = ["policy_bwd", "sim_step", "adamw"].iter().map(|s| s.to_string()).collect();
        assert_eq!(owner(&n, "policy_bwd_dz_kernel(const float *)").map(String::as_str), Some("policy_bwd"));
        assert_eq!(owner(&n, "sim_step_kernel(const float *, sim_step_t)").map(String::as_str), Some("sim_step"));
        assert!(owner(&n, "k_step_advance(FtaStepCtl *)").is_none());
    }
    #[test]
    fn classifies() {
        let summary = json!({"top_kernels": [
            {"name": "sim_step_kernel(float*)", "calls": 1280.0, "total_us": 7680.0},
            {"name": "adamw_kernel(float*)", "calls": 160.0, "total_us": 7040.0}],
            "findings": [{"id": "tail-effect", "where": "adamw_kernel(float*)", "evidence": "0.01 waves -> last wave"}],
            "graphs": {"eager_launches_per_step": 0.0}, "breakdown_pct": {"host_sync_pct": 0.0}});
        let sol = json!({"design": {"launch_us": 0.64}, "design_min_step_s": 1e-4, "ideal": {"min_step_s": 2e-5},
            "kernels": [{"kernel": "sim_step", "min_time_us": 81.8}, {"kernel": "adamw", "min_time_us": 10.2}]});
        let l: BTreeMap<String, f64> = [("sim_step".into(), 128.0), ("adamw".into(), 16.0)].into();
        let m: BTreeMap<String, String> = [("sim_step".into(), "sim".into()), ("adamw".into(), "algo".into())].into();
        let g = analyze(&summary, &sol, &l, &m, 1500.0);
        assert_eq!(g["steps_in_trace"], 10.0);
        let r: BTreeMap<String, String> = g["kernels"].as_array().unwrap().iter().map(|r| (r["kernel"].as_str().unwrap().into(), r["class"].as_str().unwrap().into())).collect();
        assert_eq!(r["adamw"], "under-occupied");
        assert_eq!(r["sim_step"], "serial-latency"); // 6 us per launch >> 4 x 0.64
        assert!(items(&g).contains_key("algo"));
    }
}

#[cfg(test)]
mod real {
    /// `TFA_GAP_PROJECT=<project> cargo test --lib gap::real -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn on_project() {
        let p = std::path::PathBuf::from(std::env::var("TFA_GAP_PROJECT").unwrap());
        let r = std::env::var("TFA_GAP_ROUND").unwrap_or("0".into());
        let rd = p.join(format!(".tfa/final/rounds/r{r}"));
        let sp: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(rd.join("speed.json")).unwrap()).unwrap();
        let g = super::write(&p, &rd.join("prof"), sp["step_median_us"].as_f64().unwrap(), &rd.join("gap.json")).unwrap();
        for (m, t) in super::items(&g) { println!("== {m}\n{t}"); }
        println!("{}", serde_json::to_string_pretty(&g["step"]).unwrap());
    }
}

/// `<fta-prof cache>/calib/<gpu>.json`: measured / design-bound ratios per slot kind on this GPU,
/// accumulated over end measurements of every project (last 32 samples per kind).
pub fn calib_file(gpu: &str) -> std::path::PathBuf {
    let n: String = gpu.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    crate::sol::cache_dir().join("calib").join(format!("{n}.json"))
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    if s.is_empty() { 1.0 } else { s[s.len() / 2] }
}

/// Fold one round's gap (predicted bound vs measured per kernel) into the GPU's calibration.
pub fn calibrate(project: &Path, gap_path: &Path) -> Res<J> {
    let g: J = serde_json::from_str(&std::fs::read_to_string(gap_path).map_err(|e| format!("{}: {e}", gap_path.display()))?).map_err(|e| e.to_string())?;
    let sol: J = serde_json::from_str(&std::fs::read_to_string(project.join(".tfa/sol.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let gpu = sol["device"]["name"].as_str().unwrap_or("unknown").to_string();
    let c = Contract::load(&project.join("native/contract.yaml"))?;
    let slot: BTreeMap<String, String> = c.kernels.iter().map(|k| (k.name.clone(), if k.slot.is_empty() { "none".to_string() } else { k.slot.clone() })).collect();
    let f = calib_file(&gpu);
    let mut cal: J = std::fs::read_to_string(&f).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(json!({"gpu": gpu, "by_slot": {}}));
    let tag = format!("{}#{}", project.display(), g["step_us"]);
    let mut seen = 0;
    for r in g["kernels"].as_array().into_iter().flatten() {
        let (Some(m), Some(b)) = (r["measured_us_per_step"].as_f64(), r["bound_us"].as_f64()) else { continue };
        if b <= 0.0 || m <= 0.0 { continue; }
        let k = r["kernel"].as_str().unwrap_or("");
        let s = slot.get(k).cloned().unwrap_or_else(|| "none".into());
        let e = &mut cal["by_slot"][&s];
        if !e.is_object() { *e = json!({"samples": []}); }
        let arr = e["samples"].as_array_mut().unwrap();
        arr.retain(|x| x["tag"] != json!(format!("{tag}/{k}")));
        arr.push(json!({"tag": format!("{tag}/{k}"), "ratio": m / b, "us_per_launch": r["us_per_launch"]}));
        let n = arr.len();
        if n > 32 { arr.drain(0..n - 32); }
        let ratios: Vec<f64> = arr.iter().filter_map(|x| x["ratio"].as_f64()).collect();
        e["ratio"] = json!(median(&ratios));
        seen += 1;
    }
    let all: Vec<f64> = cal["by_slot"].as_object().map(|o| o.values().filter_map(|v| v["ratio"].as_f64()).collect()).unwrap_or_default();
    cal["ratio_all"] = json!(median(&all));
    cal["rule"] = json!("ratio = measured / design bound per kernel (median of the last 32 end measurements per slot kind); tfa sol multiplies each kernel's bound by it for predicted_us");
    if let Some(p) = f.parent() { let _ = std::fs::create_dir_all(p); }
    crate::util::write_json(&f, &cal)?;
    Ok(json!({"file": f.display().to_string(), "summary": {"kernels": seen, "ratio_all": cal["ratio_all"],
        "by_slot": cal["by_slot"].as_object().map(|o| o.iter().map(|(k, v)| (k.clone(), v["ratio"].clone())).collect::<serde_json::Map<_, _>>())}}))
}

/// Predicted µs per kernel = design bound × calibrated ratio of its slot kind (1.0 with no calibration).
pub fn predict(gpu: &str, slot: Option<&str>, bound_us: f64) -> (f64, f64) {
    let cal: J = std::fs::read_to_string(calib_file(gpu)).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(J::Null);
    let r = slot.and_then(|s| cal["by_slot"][s]["ratio"].as_f64()).or(cal["ratio_all"].as_f64()).unwrap_or(1.0);
    (bound_us * r, r)
}
