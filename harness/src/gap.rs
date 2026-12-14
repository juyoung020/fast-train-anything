use crate::contract_types::Contract;
use crate::util::Res;
use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use std::path::Path;

fn idents(h: &str) -> impl Iterator<Item = &str> {
    h.split(|c: char| !(c.is_alphanumeric() || c == '_')).filter(|t| !t.is_empty())
}

pub fn owner<'a>(names: &'a [String], measured: &str) -> Option<&'a String> {
    let head = measured.split('(').next().unwrap_or(measured);
    names.iter().filter(|n| idents(head).any(|id| {
        let id = id.strip_prefix("k_").unwrap_or(id);
        let (id, decorated) = match id.strip_suffix("_kernel").or_else(|| id.strip_suffix("Kernel")).or_else(|| id.strip_suffix("_k")) { Some(x) => (x, true), None => (id, false) };
        id == n.as_str() || decorated && id.strip_prefix(n.as_str()).is_some_and(|r| r.starts_with('_'))
    })).max_by_key(|n| n.len())
}

pub fn tensor_pct(row: &J) -> Option<f64> {
    ["tensor_pct", "tensor_pipe_pct", "tensor_util_pct"].iter().find_map(|k| row[*k].as_f64())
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
            "call the fta-core fused MLP / reduce / AdamW parts instead of hand loops; a weak part changes through `tfa contract request`",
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

pub const DRAM_EXCESS_X: f64 = 2.0;
pub const COPY_EXPOSED_PCT: f64 = 5.0;
pub const TRANSFER_SLACK_BYTES: f64 = 256.0;
const LOOP_WINDOW: f64 = 0.8;

pub fn kernel_metrics(m: &J) -> J {
    let g = |k: &str| m[k].as_f64();
    json!({
        "dram_bytes": g("fta__dram_bytes").or(g("dram__bytes.sum")),
        "sectors_per_request": g("fta__sectors_per_request_ld"),
        "warp_exec_pct": g("fta__warp_exec_pct"),
        "branch_eff_pct": g("fta__branch_eff_pct"),
        "structure": {
            "grid_blocks": g("launch__grid_size"),
            "block_threads": g("launch__block_size"),
            "regs_per_thread": g("launch__registers_per_thread"),
            "smem_static_bytes": g("fta__static_smem_bytes"),
            "smem_dynamic_bytes": g("launch__shared_mem_per_block_dynamic"),
            "local_bytes_per_thread": g("fta__local_bytes_per_thread"),
            "blocks_per_sm": g("launch__occupancy_limit_blocks"),
            "waves": g("launch__waves_per_multiprocessor"),
            "theoretical_occupancy_pct": g("sm__maximum_warps_per_active_cycle_pct"),
            "achieved_occupancy_pct": g("sm__warps_active.avg.pct_of_peak_sustained_active"),
            "shared_wavefronts": g("l1tex__data_pipe_lsu_wavefronts_mem_shared.sum"),
            "shared_bank_conflicts": g("l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum"),
            "local_bytes": g("l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum").zip(g("l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum")).map(|(a, b)| a + b),
            "l1_hit_pct": g("l1tex__t_sector_hit_rate.pct"),
            "l2_hit_pct": g("lts__t_sector_hit_rate.pct"),
        },
    })
}

fn fill_structure_from_trace(st: &mut J, stat: &J, gpu: &[J], name: &str) {
    let launch = gpu.iter().find_map(|e| e["kind"]["Kernel"].as_object().filter(|k| k.get("name").and_then(|n| n.as_str()) == Some(name)));
    let prod = |v: Option<&J>| v.and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_f64()).product::<f64>());
    let mut set = |key: &str, v: Option<f64>| {
        if st[key].is_null() {
            if let Some(v) = v { st[key] = json!(v); }
        }
    };
    set("grid_blocks", prod(launch.and_then(|k| k.get("grid"))));
    set("block_threads", prod(launch.and_then(|k| k.get("block"))));
    set("regs_per_thread", stat["regs"].as_f64().or(launch.and_then(|k| k.get("regs")).and_then(|v| v.as_f64())));
    set("smem_dynamic_bytes", launch.and_then(|k| k.get("smem_dyn")).and_then(|v| v.as_f64()));
    set("smem_static_bytes", stat["smem_static_b"].as_f64());
}

pub fn roundtrip_bytes(c: &Contract, launches: &BTreeMap<String, f64>) -> Res<BTreeMap<String, f64>> {
    let mut out = BTreeMap::new();
    for k in &c.kernels {
        let l = launches.get(&k.name).copied().unwrap_or(0.0);
        let mut bytes = 0.0;
        for w in &k.writes {
            let Some(b) = c.buffer(w) else { continue };
            if c.kernels.iter().any(|o| o.name != k.name && o.reads.iter().any(|r| r == w)) {
                bytes += c.numel(b)? as f64 * b.dtype.bytes() as f64;
            }
        }
        out.insert(k.name.clone(), bytes * l);
    }
    Ok(out)
}

pub fn loop_transfer_bytes(events: &[J]) -> Option<f64> {
    let kernel_t: Vec<f64> = events.iter().filter(|e| e["kind"]["Kernel"].is_object()).filter_map(|e| e["start_ns"].as_f64()).collect();
    let lo = kernel_t.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = kernel_t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !(hi > lo) {
        return None;
    }
    let cut = (1.0 - LOOP_WINDOW) / 2.0 * (hi - lo);
    let bytes: f64 = events.iter().filter_map(|e| {
        let m = &e["kind"]["Memcpy"];
        let k = m["kind"].as_str()?;
        let t = e["start_ns"].as_f64()?;
        ((k.starts_with("HtoD") || k.starts_with("DtoH")) && t >= lo + cut && t <= hi - cut).then(|| m["bytes"].as_f64().unwrap_or(0.0))
    }).sum();
    Some(bytes / LOOP_WINDOW)
}

pub const OUTSIDE_PHASES: &str = "outside phases";

pub fn time_map(phases: &[J], kernel_us: f64) -> Vec<J> {
    let mut v: Vec<J> = phases.iter().map(|p| {
        let mut p = p.clone();
        p["us_per_step"] = json!(p["pct_of_kernel"].as_f64().unwrap_or(0.0) / 100.0 * kernel_us);
        p
    }).collect();
    v.sort_by(|a, b| b["us_per_step"].as_f64().unwrap_or(0.0).total_cmp(&a["us_per_step"].as_f64().unwrap_or(0.0)));
    let inside: f64 = v.iter().filter_map(|p| p["us_per_step"].as_f64()).sum();
    let rest = (kernel_us - inside).max(0.0);
    v.push(json!({"phase": OUTSIDE_PHASES, "us_per_step": rest, "pct_of_kernel": if kernel_us > 0.0 { 100.0 * rest / kernel_us } else { 0.0 }}));
    v
}

pub fn slowest_phase(r: &J) -> Option<String> {
    let p = r["phases"].as_array()?.iter().filter(|x| x["phase"] != OUTSIDE_PHASES).max_by(|a, b| a["us_per_step"].as_f64().unwrap_or(0.0).total_cmp(&b["us_per_step"].as_f64().unwrap_or(0.0)))?;
    Some(format!("`{}` {:.1} us/step ({:.0}% of the kernel)", p["phase"].as_str().unwrap_or(""), p["us_per_step"].as_f64().unwrap_or(0.0), p["pct_of_kernel"].as_f64().unwrap_or(0.0)))
}

pub fn why_slow(r: &J) -> String {
    let mut v = vec![format!("measured {:.1} us/step vs bound {:.1} us ({:.1}x)", r["measured_us_per_step"].as_f64().unwrap_or(0.0), r["bound_us"].as_f64().unwrap_or(0.0), r["gap_x"].as_f64().unwrap_or(0.0))];
    if let (Some(m), Some(n)) = (r["dram_bytes_per_step"].as_f64(), r["bytes_needed"].as_f64()) {
        v.push(format!("DRAM {m:.0} B/step vs {n:.0} B needed (dram_ratio {:.1})", r["dram_ratio"].as_f64().unwrap_or(0.0)));
    }
    if let Some(s) = r["sectors_per_request"].as_f64() {
        v.push(format!("{s:.1} sectors_per_request (ideal 4)"));
    }
    if let Some(w) = r["warp_exec_pct"].as_f64() {
        v.push(format!("warp_exec_pct {w:.0}"));
    }
    if let Some(b) = r["branch_eff_pct"].as_f64() {
        v.push(format!("branch_eff_pct {b:.0}"));
    }
    if let Some(t) = r["achieved_tflops"].as_f64() {
        v.push(format!("{t:.2} TFLOPS achieved"));
    }
    if let Some(p) = r["phases"].as_array().filter(|p| !p.is_empty()) {
        v.push(format!("slowest phase {}", slowest_phase(r).unwrap_or_default()));
        v.push(format!("time map {}", p.iter().map(|x| format!("{} {:.1} us/step ({:.0}%)", x["phase"].as_str().unwrap_or(""), x["us_per_step"].as_f64().unwrap_or(0.0), x["pct_of_kernel"].as_f64().unwrap_or(0.0))).collect::<Vec<_>>().join(", ")));
    }
    if let Some(w) = r["waves"].as_f64() {
        v.push(format!("{w:.2} waves"));
    }
    if let Some(s) = r["spill"].as_str() {
        v.push(format!("spills: {s}"));
    }
    v.join(", ")
}

pub fn why_slow_lines(g: &J, kernels: &[String]) -> String {
    g["kernels"].as_array().into_iter().flatten()
        .filter(|r| r["measured_us_per_step"].is_number() && (kernels.is_empty() || kernels.iter().any(|k| r["kernel"].as_str() == Some(k.as_str()))))
        .take(5)
        .map(|r| format!("- why `{}` is slow: {}", r["kernel"].as_str().unwrap_or(""), why_slow(r)))
        .collect::<Vec<_>>().join("\n")
}

pub fn transfer_check(g: &J, export: Option<u64>) -> Option<String> {
    let b = g["step"]["host_transfer_bytes_per_step"].as_f64()?;
    let allowed = export.unwrap_or(0) as f64 + TRANSFER_SLACK_BYTES;
    (b > allowed).then(|| format!("host_transfer_bytes_per_step {b:.0} B is above the contract's host_export_bytes_per_step {} B (+{TRANSFER_SLACK_BYTES:.0} B slack): the step loop copies between host and device (B2)", export.unwrap_or(0)))
}

pub fn analyze(summary: &J, sol: &J, launches: &BTreeMap<String, f64>, kernel_module: &BTreeMap<String, String>, step_us: f64) -> J {
    let names: Vec<String> = launches.keys().cloned().collect();
    let launch_us = sol["design"]["launch_us"].as_f64().or_else(|| sol["latency"]["launch_us"].as_f64()).unwrap_or(1.0);
    let mut meas: BTreeMap<String, (f64, f64, Vec<String>)> = BTreeMap::new();
    let mut counters: BTreeMap<String, (Option<f64>, Option<f64>, Option<f64>, Option<f64>)> = BTreeMap::new();
    let mut structure: BTreeMap<String, (f64, J)> = BTreeMap::new();
    let mut unowned_us = 0.0;
    let all = summary["kernels_all"].as_array().or(summary["top_kernels"].as_array());
    for k in all.into_iter().flatten() {
        let n = k["name"].as_str().unwrap_or("");
        let t = k["total_us"].as_f64().or_else(|| k["total_ns"].as_f64().map(|x| x / 1e3)).unwrap_or(0.0);
        let c = k["calls"].as_f64().unwrap_or(0.0);
        match owner(&names, n) {
            Some(o) => {
                let e = meas.entry(o.clone()).or_default();
                e.0 += t;
                if c > e.1 { e.1 = c; }
                e.2.push(n.split('(').next().unwrap_or(n).to_string());
                if k["structure"].is_object() && structure.get(o).is_none_or(|(bt, _)| t > *bt) {
                    structure.insert(o.clone(), (t, k["structure"].clone()));
                }
                let c0 = counters.entry(o.clone()).or_default();
                if let Some(d) = k["dram_bytes"].as_f64() { c0.0 = Some(c0.0.unwrap_or(0.0) + d * c.max(1.0)); }
                if let Some(s) = k["sectors_per_request"].as_f64() { c0.1 = Some(c0.1.map_or(s, |x: f64| x.max(s))); }
                if let Some(w) = k["warp_exec_pct"].as_f64() { c0.2 = Some(c0.2.map_or(w, |x: f64| x.min(w))); }
                if let Some(b) = k["branch_eff_pct"].as_f64() { c0.3 = Some(c0.3.map_or(b, |x: f64| x.min(b))); }
            }
            None => unowned_us += t,
        }
    }
    let mut ns: Vec<f64> = meas.iter().filter_map(|(k, v)| launches.get(k).filter(|l| **l > 0.0).map(|l| v.1 / l)).collect();
    ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n_steps = ns.get(ns.len() / 2).copied().unwrap_or(1.0).max(1.0);
    let mut waves: BTreeMap<String, f64> = BTreeMap::new();
    let mut spill: BTreeMap<String, String> = BTreeMap::new();
    let mut gain: BTreeMap<String, f64> = BTreeMap::new();
    let mut tflops: BTreeMap<String, f64> = BTreeMap::new();
    let mut phases: BTreeMap<String, Vec<J>> = BTreeMap::new();
    for r in summary["regions"].as_array().into_iter().flatten() {
        if let Some(o) = owner(&names, r["kernel"].as_str().unwrap_or("")) {
            phases.entry(o.clone()).or_default().push(json!({"phase": r["region"], "mean_us": r["mean_us"], "pct_of_kernel": r["pct_of_kernel"]}));
        }
    }
    for r in summary["roofline"].as_array().into_iter().flatten() {
        if let (Some(o), Some(t)) = (owner(&names, r["kernel"].as_str().unwrap_or("")), r["achieved_tflops"].as_f64()) {
            let e = tflops.entry(o.clone()).or_insert(t);
            *e = e.max(t);
        }
    }
    for f in summary["findings_all"].as_array().or(summary["findings"].as_array()).into_iter().flatten() {
        let w = f["where"].as_str().or(f["where_"].as_str()).unwrap_or("");
        let Some(o) = owner(&names, w) else { continue };
        let ev = f["evidence"].as_str().unwrap_or("");
        if let Some(x) = f["expected_gain"].as_f64() {
            let e = gain.entry(o.clone()).or_insert(x);
            *e = e.max(x);
        }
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
        let tensor = tensor_pct(&sr);
        let roof = sr["bw_pct"].as_f64().unwrap_or(0.0).max(sr["flops_pct"].as_f64().unwrap_or(0.0)).max(tensor.unwrap_or(0.0));
        let w = waves.get(&k).copied();
        let spills = spill.contains_key(&k) || b["spill_bytes"].as_f64().is_some_and(|x| x > 0.0);
        let class = if roof >= 60.0 && !spills && us <= crate::judge::ROOFLINE_MAX_X * bound {
            "roofline"
        } else if w.is_some_and(|w| w < 0.5) {
            "under-occupied"
        } else if per_launch <= 4.0 * launch_us && lps >= 8.0 {
            "launch-latency"
        } else {
            "serial-latency"
        };
        let gap = (us - bound).max(0.0);
        let (dram, sectors, warp, branch) = counters.get(&k).copied().unwrap_or_default();
        let dram_step = dram.map(|d| d / n_steps);
        let needed = b["bytes"].as_f64().filter(|x| *x > 0.0);
        let dram_ratio = dram_step.zip(needed).map(|(m, n)| m / n);
        let mut tech = menu(class);
        if lps >= 8.0 && class != "launch-latency" { tech.extend(menu("launch-latency").into_iter().take(1)); }
        rows.push(json!({
            "kernel": k, "module": kernel_module.get(&k), "device_kernels": dev, "class": class,
            "measured_us_per_step": us, "bound_us": bound, "gap_us": gap, "gap_x": if bound > 0.0 { us / bound } else { 0.0 },
            "launches_per_step": calls / n_steps, "contract_launches_per_step": lps, "us_per_launch": per_launch,
            "launch_floor_us": launch_us, "waves": w, "spill": spill.get(&k), "dram_pct": sr["bw_pct"], "flop_pct": sr["flops_pct"], "tensor_pct": tensor,
            "target_us": bound.max(us * 0.5).min(us),
            "dram_bytes_per_step": dram_step, "bytes_needed": needed, "dram_ratio": dram_ratio, "sectors_per_request": sectors, "warp_exec_pct": warp, "branch_eff_pct": branch,
            "achieved_tflops": tflops.get(&k), "expected_gain_us": gain.get(&k).map(|x| x * step_us), "phases": phases.get(&k).map(|v| time_map(v, us)),
            "techniques": tech, "structure": structure.get(&k).map(|x| x.1.clone()),
        }));
    }
    rows.sort_by(|a, b| b["gap_us"].as_f64().unwrap_or(-1.0).partial_cmp(&a["gap_us"].as_f64().unwrap_or(-1.0)).unwrap());
    let design_us = sol["design_min_step_s"].as_f64().unwrap_or(0.0) * 1e6;
    let ideal_us = sol["ideal"]["min_step_s"].as_f64().unwrap_or(0.0) * 1e6;
    let bd = &summary["breakdown_pct"];
    let idle_pct = bd["gpu_idle_pct"].as_f64();
    let idle = idle_pct.unwrap_or(0.0) / 100.0 * step_us;
    let copy_only = bd["copy_only_pct"].as_f64().unwrap_or(0.0);
    let cp = &summary["critical_path"];
    let unexplained_pct = cp["by_kind_pct"]["gap"].as_f64();
    let unexplained_where: Vec<J> = cp["top"].as_array().into_iter().flatten().filter(|p| p["kind"] == "gap").cloned().collect();
    let uncert = summary["clock"]["uncert_pct_of_step"].as_f64();
    let g = &summary["graphs"];
    let eager = g["eager_launches_per_step"].as_f64().unwrap_or(0.0);
    let host_sync = bd["host_sync_pct"].as_f64().unwrap_or(0.0);
    let mut step_class = vec![];
    if eager > 1.5 { step_class.push("graph-incomplete"); }
    if idle > 0.1 * step_us { step_class.push("gpu-idle"); }
    if copy_only > COPY_EXPOSED_PCT { step_class.push("memcpy"); }
    let transfer = summary["transfers"]["bytes_in_loop"].as_f64().map(|b| b / n_steps);
    json!({
        "step_us": step_us, "design_us": design_us, "ideal_us": ideal_us,
        "x_over_design": if design_us > 0.0 { step_us / design_us } else { 0.0 },
        "bound_broken": (step_us > 0.0 && step_us < ideal_us).then(|| format!("measured {step_us:.1} us/step is below the ideal bound {ideal_us:.1} us: the bound model overstates a term (tfa sol ideal.terms_us) and must be corrected before it ranks anything")),
        "kernel_sum_us": kernel_sum, "unattributed_kernel_us": unowned_us / n_steps, "idle_us": idle,
        "steps_in_trace": n_steps,
        "step": {"classes": step_class, "eager_launches_per_step": eager, "graph_launches": g["launches"], "kernels_per_graph_launch": g["avg_kernels_per_launch"],
                 "host_sync_pct": host_sync, "gpu_idle_pct": idle_pct, "copy_only_pct": copy_only, "copy_overlapped_pct": bd["copy_overlapped_pct"],
                 "idle_gaps": summary["idle_gaps"], "critical_path": {"replay_error_pct": cp["replay_error_pct"], "unexplained_pct": unexplained_pct, "unexplained_where": unexplained_where},
                 "peak_live_bytes": summary["memory"]["peak_live_bytes"], "clock_uncert_pct": uncert, "host_transfer_bytes_per_step": transfer, "techniques": if step_class.is_empty() { vec![] } else { step_menu() }},
        "kernels": rows,
        "rule": "gap = measured - design bound per kernel (us per training step); target_us = max(bound, measured/2) for the next round; keep a change only if the end measurement is faster and verify passes",
    })
}

pub fn write(project: &Path, prof: &Path, step_us: f64, out: &Path, run_id: &str, round: usize) -> Res<J> {
    let mut summary: J = serde_json::from_str(&std::fs::read_to_string(prof.join("summary.json")).map_err(|e| format!("{}: {e}", prof.display()))?).map_err(|e| e.to_string())?;
    let rd = |f: &str| std::fs::read_to_string(prof.join(f)).ok().and_then(|t| serde_json::from_str::<J>(&t).ok()).unwrap_or(J::Null);
    let ses = rd("session.json");
    if let Some(k) = ses["kernels"].as_array() {
        summary["kernels_all"] = J::Array(k.iter().map(|k| {
            let mut r = kernel_metrics(&k["metrics"]);
            fill_structure_from_trace(&mut r["structure"], &k["static_info"], ses["gpu"].as_array().map(|v| v.as_slice()).unwrap_or(&[]), k["name"].as_str().unwrap_or(""));
            r["name"] = k["name"].clone();
            r["calls"] = k["calls"].clone();
            r["total_ns"] = k["total_ns"].clone();
            r
        }).collect());
    }
    if let Some(ev) = ses["gpu"].as_array() {
        summary["transfers"] = json!({"bytes_in_loop": loop_transfer_bytes(ev)});
    }
    let an = rd("analysis.json");
    if an["analysis"]["findings"].is_array() {
        summary["findings_all"] = an["analysis"]["findings"].clone();
    }
    let sol: J = serde_json::from_str(&std::fs::read_to_string(project.join(".tfa/sol.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let c = Contract::load(&project.join("native/contract.yaml"))?;
    let l = crate::sol::launches(&c)?;
    let km: BTreeMap<String, String> = c.kernels.iter().map(|k| (k.name.clone(), k.module.clone())).collect();
    let mut g = analyze(&summary, &sol, &l, &km, step_us);
    let rt = roundtrip_bytes(&c, &l)?;
    if let Some(ks) = g["kernels"].as_array_mut() {
        for r in ks {
            if let Some(b) = r["kernel"].as_str().and_then(|k| rt.get(k)) {
                r["global_roundtrip_bytes_per_step"] = json!(b);
            }
        }
    }
    g["global_roundtrip_bytes_per_step"] = json!(rt.values().sum::<f64>());
    g["launches_per_step"] = json!(g["kernels"].as_array().into_iter().flatten().filter_map(|r| r["launches_per_step"].as_f64()).sum::<f64>());
    g["run_id"] = json!(run_id);
    g["round"] = json!(round);
    g["contract_sha"] = json!(crate::judge::contract_sha(project));
    crate::util::write_json(out, &g)?;
    Ok(g)
}

pub fn items(g: &J) -> BTreeMap<String, String> {
    let step = g["step_us"].as_f64().unwrap_or(1.0);
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for r in g["kernels"].as_array().into_iter().flatten() {
        let gap = r["gap_us"].as_f64().unwrap_or(0.0);
        if gap < 0.03 * step { continue; }
        let m = r["module"].as_str().unwrap_or("runner").to_string();
        out.entry(m).or_default().push(format!(
            "- {k} [{c}]: why slow: {why}. Measured {us:.1} us/step ({lps:.0} launches x {pl:.2} us; device kernels {dev}) vs design bound {b:.1} us -> gap {gap:.1} us ({gx:.0}x){w}{s}. Target this round: <= {t:.1} us/step (bound {b:.1}). Techniques: {tech}",
            why = why_slow(r), k = r["kernel"].as_str().unwrap_or(""), c = r["class"].as_str().unwrap_or(""), us = r["measured_us_per_step"].as_f64().unwrap_or(0.0),
            lps = r["launches_per_step"].as_f64().unwrap_or(0.0), pl = r["us_per_launch"].as_f64().unwrap_or(0.0),
            dev = r["device_kernels"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(", ")).unwrap_or_default(),
            b = r["bound_us"].as_f64().unwrap_or(0.0), gx = r["gap_x"].as_f64().unwrap_or(0.0),
            w = format!("{}{}", r["waves"].as_f64().map(|w| format!(", {w:.2} waves")).unwrap_or_default(), structure_note(&r["structure"])),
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
        assert_eq!(r["sim_step"], "serial-latency");
        assert!(items(&g).contains_key("algo"));
    }
    #[test]
    fn tensor_pipe_counts_as_roofline() {
        let summary = json!({"top_kernels": [{"name": "mlp_kernel(float*)", "calls": 10.0, "total_us": 1000.0}],
            "sol_table": [{"kernel": "mlp", "bw_pct": 5.0, "flops_pct": 3.0, "tensor_pct": 82.0}],
            "graphs": {"eager_launches_per_step": 0.0}, "breakdown_pct": {"host_sync_pct": 0.0}});
        let sol = json!({"design": {"launch_us": 1.0}, "kernels": [{"kernel": "mlp", "min_time_us": 50.0}]});
        let l: BTreeMap<String, f64> = [("mlp".into(), 1.0)].into();
        let m: BTreeMap<String, String> = [("mlp".into(), "algo".into())].into();
        let g = analyze(&summary, &sol, &l, &m, 200.0);
        assert_eq!(g["kernels"][0]["class"], "roofline");
        assert_eq!(g["kernels"][0]["tensor_pct"], 82.0);
        let s2 = json!({"top_kernels": [{"name": "mlp_kernel(float*)", "calls": 10.0, "total_us": 1000.0}], "sol_table": [{"kernel": "mlp", "bw_pct": 5.0}]});
        assert!(analyze(&s2, &sol, &l, &m, 200.0)["kernels"][0]["tensor_pct"].is_null());
    }
}

#[cfg(test)]
mod real {
        #[test]
    #[ignore]
    fn on_project() {
        let p = std::path::PathBuf::from(std::env::var("TFA_GAP_PROJECT").unwrap());
        let r = std::env::var("TFA_GAP_ROUND").unwrap_or("0".into());
        let rd = p.join(format!(".tfa/final/rounds/r{r}"));
        let sp: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(rd.join("speed.json")).unwrap()).unwrap();
        let g = super::write(&p, &rd.join("prof"), sp["step_median_us"].as_f64().unwrap(), &rd.join("gap.json"), "replay", r.parse().unwrap_or(0)).unwrap();
        for (m, t) in super::items(&g) { println!("== {m}\n{t}"); }
        println!("{}", serde_json::to_string_pretty(&g["step"]).unwrap());
    }
}

pub const STRUCTURE_HEAD: [&str; 12] = ["kernel", "launches/step", "grid x block", "waves", "occupancy (theory/achieved %)", "smem static+dynamic", "smem wavefronts/launch", "regs", "local B/thread reserved / moved", "DRAM / needed", "between-kernel global B/step", "checks"];

fn opt(v: &J, d: usize) -> String {
    v.as_f64().map(|x| format!("{x:.d$}")).unwrap_or_else(|| "-".into())
}

pub fn structure_rows(g: &J) -> Vec<Vec<String>> {
    let mut rows = vec![];
    for r in g["kernels"].as_array().into_iter().flatten() {
        let s = &r["structure"];
        let lps = r["launches_per_step"].as_f64();
        let waves = s["waves"].as_f64().or(r["waves"].as_f64());
        let local = s["local_bytes"].as_f64().unwrap_or(0.0);
        let mut checks = vec![];
        if let Some(l) = lps {
            checks.push(if l >= crate::judge::LOOP_LAUNCHES_MIN { "P4 many launches" } else { "P4 ok" });
        }
        if let Some(d) = r["dram_ratio"].as_f64() {
            checks.push(if d > DRAM_EXCESS_X { "B1/B3 rereads" } else { "B1/B3 ok" });
        }
        if let Some(w) = waves {
            checks.push(if w < 1.0 { "B5 under one wave" } else { "B5 ok" });
        }
        checks.push(if local > 0.0 || r["spill"].is_string() { "P5 local memory" } else { "P5 ok" });
        rows.push(vec![
            r["kernel"].as_str().unwrap_or("").to_string(),
            opt(&r["launches_per_step"], 1),
            format!("{} x {}", opt(&s["grid_blocks"], 0), opt(&s["block_threads"], 0)),
            waves.map(|w| format!("{w:.2}")).unwrap_or_else(|| "-".into()),
            format!("{} / {}", opt(&s["theoretical_occupancy_pct"], 0), opt(&s["achieved_occupancy_pct"], 0)),
            format!("{} + {}", opt(&s["smem_static_bytes"], 0), opt(&s["smem_dynamic_bytes"], 0)),
            opt(&s["shared_wavefronts"], 0),
            opt(&s["regs_per_thread"], 0),
            format!("{} / {}", opt(&s["local_bytes_per_thread"], 0), opt(&s["local_bytes"], 0)),
            opt(&r["dram_ratio"], 2),
            opt(&r["global_roundtrip_bytes_per_step"], 0),
            checks.join(", "),
        ]);
    }
    rows
}

pub fn structure_step(g: &J) -> String {
    let st = &g["step"];
    format!("launches per step {} (graph launches {}), host copies inside the step {} B (B2), global bytes between kernels {} B/step, host sync {}% of the step",
        opt(&g["launches_per_step"], 1), opt(&st["graph_launches"], 0), opt(&st["host_transfer_bytes_per_step"].as_f64().map(|x| json!(x.abs())).unwrap_or(J::Null), 0), opt(&g["global_roundtrip_bytes_per_step"], 0), opt(&st["host_sync_pct"], 1))
}

pub fn structure_md(g: &J) -> String {
    let mut s = format!("{}\n\n| {} |\n|{}|\n", structure_step(g), STRUCTURE_HEAD.join(" | "), STRUCTURE_HEAD.iter().map(|_| "---").collect::<Vec<_>>().join("|"));
    for r in structure_rows(g) {
        s += &format!("| {} |\n", r.join(" | "));
    }
    s
}

pub fn structure_run(env: &crate::native_cli::Env, a: &crate::native_cli::NativeStructureArgs) -> Res<crate::util::Outcome> {
    let p = env.path(&a.gap);
    let Ok(t) = std::fs::read_to_string(&p) else {
        return Ok(crate::util::Outcome::fail(&format!("no end measurement at {}", p.display()), "run `tfa go` or the end measurement first"));
    };
    let mut g: J = serde_json::from_str(&t).map_err(|e| format!("{}: {e}", p.display()))?;
    if let Some(prof) = &a.prof {
        let step = g["step_us"].as_f64().unwrap_or(0.0);
        g = write(&env.project, &env.path(prof), step, &env.path(".tfa/structure_gap.json"), g["run_id"].as_str().unwrap_or(""), g["round"].as_u64().unwrap_or(0) as usize)?;
    }
    let rows: Vec<J> = structure_rows(&g).into_iter().map(|r| json!(STRUCTURE_HEAD.iter().zip(r).map(|(h, v)| (h.to_string(), json!(v))).collect::<serde_json::Map<_, _>>())).collect();
    let data = json!({"step": structure_step(&g), "kernels": rows, "gap": p.display().to_string()});
    Ok(crate::util::Outcome::new("info", data, structure_md(&g)))
}

fn structure_note(s: &J) -> String {
    let (Some(g), Some(b)) = (s["grid_blocks"].as_f64(), s["block_threads"].as_f64()) else { return String::new() };
    let mut t = format!(", grid {g:.0} x block {b:.0}");
    if let Some(a) = s["achieved_occupancy_pct"].as_f64() { t += &format!(", achieved occupancy {a:.0}%"); }
    let smem = s["smem_static_bytes"].as_f64().unwrap_or(0.0) + s["smem_dynamic_bytes"].as_f64().unwrap_or(0.0);
    t += &format!(", shared memory {smem:.0} B/block");
    if let Some(l) = s["local_bytes_per_thread"].as_f64().filter(|l| *l > 0.0) { t += &format!(", local memory {l:.0} B/thread"); }
    t
}

#[cfg(test)]
mod structure_fill {
    use super::*;

    #[test]
    fn launch_shape_comes_from_the_trace_when_counters_are_missing() {
        let mut r = kernel_metrics(&json!({}));
        let gpu = vec![json!({"kind": {"Kernel": {"name": "k(int)", "grid": [64, 1, 1], "block": [512, 1, 1], "smem_dyn": 0, "regs": 128}}})];
        fill_structure_from_trace(&mut r["structure"], &json!({"regs": 128, "smem_static_b": 1792}), &gpu, "k(int)");
        let st = &r["structure"];
        assert_eq!(st["grid_blocks"], json!(64.0));
        assert_eq!(st["block_threads"], json!(512.0));
        assert_eq!(st["regs_per_thread"], json!(128.0));
        assert_eq!(st["smem_static_bytes"], json!(1792.0));
    }
}
