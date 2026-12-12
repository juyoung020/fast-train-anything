//! `tfa sol` — Task C2: two lower bounds on one training step, from measured device ceilings.
//!
//! 1. **design lower bound** (`design_min_step_s`, per kernel `kernels[].min_time_us`): for every contract
//!    kernel, launches per step × max(bytes / DRAM BW, FLOPs / peak FLOPS, dependent stages × min launch
//!    latency). Bytes = the kernel's reads + writes (or its `bytes` override), FLOPs = its `flops`.
//! 2. **ideal lower bound** (`min_step_s`, `max_env_steps_per_s`): only what must leave the chip each step
//!    (persistent env / weight / optimizer state read + written once, experience written once), only the
//!    necessary FLOPs (2·P per forward sample, 6·P per trained sample, ~10·P per optimizer update), and the
//!    latency floor of any implementation: ONE launch (the whole step as one persistent kernel / graph — no
//!    data dependency forces a second launch) plus the irreducible dependent stages (env-step recurrence ×
//!    (MLP depth + 1), parallel-scan GAE, the update recurrence × (2·depth + 1)) at the cheapest measured
//!    on-chip sync (min of block barrier and grid barrier). Never uses the reference's stage/launch count.
//!
//! Every contract is one implementation, so `design_min_step_s = max(Σ kernel bounds, min_step_s)`:
//! design ≥ ideal always (`design.floored_by_ideal` says when the ideal term was the larger one).
//!
//! Ceilings: `fta-prof roofline --measure` (measured once per GPU, cached) for `--gpu auto`, else the peak
//! table. Agents are asked to go below both; correctness is the only gate. Lane G reads
//! `design_min_step_s`, `min_step_s`, `max_env_steps_per_s`.
use crate::contract_types::{Contract, Dim, Step};
use crate::native_cli::{Env, SolArgs};
use crate::result_types::{Cost, Device, KernelBound, SolReport, Speed};
use crate::spec_types::Spec;
use crate::unit::Outcome;
use crate::util::{write_json, Res};
use serde_json::{json, Value as J};
use std::collections::BTreeMap;

/// Fallback (no GPU to measure): min latency of one dependent kernel launch inside a captured graph (us).
pub const LAUNCH_US: f64 = 2.0;
/// Fallback (no GPU to measure): min latency of one dependent on-chip stage (us).
pub const STAGE_US: f64 = 0.1;
/// Fallback (no GPU to measure): min latency of one dependent stage inside one block (bar.sync), us.
pub const BLOCK_STAGE_US: f64 = 0.03;


/// fta-prof's cache dir (`$FTA_PROF_CACHE`, else LOCALAPPDATA / XDG_CACHE_HOME / ~/.cache + `fta-prof`).
pub fn cache_dir() -> std::path::PathBuf {
    use std::path::PathBuf;
    if let Ok(p) = std::env::var("FTA_PROF_CACHE") {
        return PathBuf::from(p);
    }
    let base = std::env::var("LOCALAPPDATA").or_else(|_| std::env::var("XDG_CACHE_HOME")).map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join(".cache"));
    base.join("fta-prof")
}

/// `<cache>/latency/<gpu>.json`, next to fta-prof's `<cache>/ceilings/<gpu>.json` (same name rule).
pub fn latency_file(cache: &std::path::Path, gpu: &str) -> std::path::PathBuf {
    let n: String = gpu.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    cache.join("latency").join(format!("{n}.json"))
}

/// Dependent-stage latencies of this GPU: cached, else measured once with the probe and cached.
/// `force` re-measures. Returns the probe JSON with `source` = cached | measured.
pub fn latency_with(cache: &std::path::Path, gpu: &str, force: bool) -> Res<J> {
    let f = latency_file(cache, gpu);
    if !force {
        if let Some(mut v) = std::fs::read_to_string(&f).ok().and_then(|t| serde_json::from_str::<J>(&t).ok()) {
            if v["graph_node_us"].as_f64().is_some() && v["grid_sync_us"].as_f64().is_some() {
                v["source"] = json!("cached");
                return Ok(v);
            }
        }
    }
    let v = probe::measure()?;
    if let Some(e) = v["error"].as_str() {
        return Err(format!("latency probe: {e}"));
    }
    if v["graph_node_us"].as_f64().filter(|x| *x > 0.0).is_none() || v["grid_sync_us"].as_f64().filter(|x| *x > 0.0).is_none() {
        return Err(format!("latency probe: implausible result {v}"));
    }
    std::fs::create_dir_all(f.parent().unwrap()).map_err(|e| e.to_string())?;
    std::fs::write(&f, serde_json::to_string_pretty(&v).unwrap()).map_err(|e| e.to_string())?;
    Ok(v)
}

/// Fill `ce.launch_us` / `ce.stage_us`: env overrides (`FTA_SOL_LAUNCH_US`, `FTA_SOL_STAGE_US`) win, then the
/// measured/cached probe (`measure` = a real device is selected), else the fallback constants.
pub fn apply_latency(ce: &mut Ceil, probe: Option<J>, notes: &mut Vec<String>) {
    let (mut l, mut s, mut b, mut src) = (LAUNCH_US, STAGE_US, BLOCK_STAGE_US, "assumed".to_string());
    if let Some(v) = &probe {
        l = v["graph_node_us"].as_f64().unwrap_or(l);
        s = v["grid_sync_us"].as_f64().unwrap_or(s);
        b = v["block_stage_us"].as_f64().unwrap_or(b);
        src = v["source"].as_str().unwrap_or("measured").to_string();
        ce.latency = v.clone();
    } else {
        notes.push(format!("stage latency not measured: assumed {LAUNCH_US} us per launch, {STAGE_US} us per on-chip stage"));
    }
    let ov = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok());
    if let Some(x) = ov("FTA_SOL_LAUNCH_US") {
        l = x;
        src = "env".into();
    }
    if let Some(x) = ov("FTA_SOL_STAGE_US") {
        s = x;
        b = b.min(x);
        src = "env".into();
    }
    ce.launch_us = l;
    ce.stage_us = s;
    ce.block_stage_us = b;
    ce.latency_source = src;
}

/// name, DRAM GB/s, fp32 TFLOPS, bf16 dense TFLOPS, SM version
const PEAKS: &[(&str, f64, f64, f64, u32)] = &[
    ("RTX 5090", 1792.0, 104.8, 209.5, 120),
    ("RTX 5080", 960.0, 56.3, 112.6, 120),
    ("RTX 5070 Ti", 896.0, 43.9, 87.9, 120),
    ("RTX 5070", 672.0, 30.9, 61.7, 120),
    ("RTX 4090", 1008.0, 82.6, 165.2, 89),
    ("RTX 4080", 717.0, 48.7, 97.5, 89),
    ("RTX 3090", 936.0, 35.6, 71.0, 86),
    ("L40S", 864.0, 91.6, 362.0, 89),
    ("A100", 2039.0, 19.5, 312.0, 80),
    ("H100", 3350.0, 66.9, 989.0, 90),
    ("H200", 4800.0, 66.9, 989.0, 90),
    ("B200", 8000.0, 80.0, 2250.0, 100),
];

fn peak(name: &str) -> Option<&'static (&'static str, f64, f64, f64, u32)> {
    let n = name.to_lowercase();
    PEAKS.iter().filter(|p| n.contains(&p.0.to_lowercase())).max_by_key(|p| p.0.len())
}

#[derive(Debug, Clone, Default)]
pub struct Ceil {
    pub name: String,
    /// measured | cached | spec | nominal
    pub source: String,
    pub dram_gbs: f64,
    pub fp32_tflops: f64,
    pub bf16_tflops: f64,
    pub sm: u32,
    /// min latency of one dependent launch (graph node), us
    pub launch_us: f64,
    /// min latency of one dependent on-chip stage (grid barrier in a persistent kernel), us
    pub stage_us: f64,
    /// min latency of one dependent stage inside one block (bar.sync + shared memory), us
    pub block_stage_us: f64,
    /// measured | cached | env | assumed
    pub latency_source: String,
    /// probe values as measured (graph_node_us, eager_launch_us, grid_sync_us, block_stage_us)
    pub latency: J,
}

/// Device ceilings: `--gpu auto` asks fta-prof (measured roofline, cached per GPU), else the peak table.
pub fn ceilings(env: &Env, gpu: &str, notes: &mut Vec<String>) -> Ceil {
    let from_table = |n: &str, src: &str| peak(n).map(|p| Ceil { name: n.to_string(), source: src.into(), dram_gbs: p.1, fp32_tflops: p.2, bf16_tflops: p.3, sm: p.4, ..Default::default() });
    if gpu != "auto" {
        if let Some(c) = from_table(gpu, "spec") {
            return c;
        }
        notes.push(format!("unknown GPU `{gpu}`: using the RTX 5070 Ti peak table"));
        return from_table("RTX 5070 Ti", "nominal").unwrap();
    }
    if let Ok(fp) = crate::baseline::fta_prof_path(env, None) {
        if let Ok(o) = std::process::Command::new(&fp).args(["--json", "roofline", "--measure"]).output() {
            let out = String::from_utf8_lossy(&o.stdout);
            if let Some(v) = out.lines().rev().find_map(|l| serde_json::from_str::<J>(l).ok()) {
                let c = &v["ceilings"];
                if let (Some(bw), Some(f)) = (c["dram_gbs"].as_f64(), c["fp32_tflops"].as_f64()) {
                    let name = c["gpu"].as_str().unwrap_or("").to_string();
                    let t = peak(&name);
                    let ratio = t.map(|p| p.3 / p.2).unwrap_or(2.0);
                    if t.is_none() {
                        notes.push("bf16 peak = 2 x measured fp32 (GPU not in the peak table)".into());
                    }
                    return Ceil { name, source: c["source"].as_str().unwrap_or("measured").into(), dram_gbs: bw, fp32_tflops: f, bf16_tflops: f * ratio, sm: t.map(|p| p.4).unwrap_or(0), ..Default::default() };
                }
            }
        }
    }
    notes.push("no measured ceilings (no GPU or fta-prof roofline failed): bounds use the RTX 5070 Ti peak table".into());
    from_table("RTX 5070 Ti", "nominal").unwrap()
}


/// Dims of the spec as a contract-style evaluator (`t_len+1`, `n_env*t_len`).
fn spec_dims(spec: &Spec) -> Contract {
    let mut dims: BTreeMap<String, Dim> = spec.problem_size.iter().map(|(k, v)| (k.clone(), Dim::N(*v))).collect();
    for (k, v) in &spec.dims {
        if !k.contains(['+', '-', '*', '/']) {
            dims.insert(k.clone(), v.clone());
        }
    }
    Contract { dims, ..Default::default() }
}

fn numel(c: &Contract, shape: &[Dim]) -> f64 {
    shape.iter().map(|d| c.eval(d).unwrap_or(1.0)).product()
}

fn ps(spec: &Spec, k: &str) -> Option<f64> {
    spec.problem_size.get(k).map(|v| *v as f64)
}

/// Ideal lower bound of one training step.
pub fn ideal(spec: &Spec, ce: &Ceil, notes: &mut Vec<String>) -> J {
    let d = spec_dims(spec);
    let native_bytes = |dt: crate::contract_types::DType| if dt == crate::contract_types::DType::F64 && spec.fp32_ok { 4.0 } else { dt.bytes() as f64 };
    let (mut state_b, mut params) = (0.0, 0.0);
    for t in &spec.state {
        let role = t.role.as_deref().unwrap_or("");
        if !matches!(role, "sim_state" | "params" | "opt_state") {
            continue;
        }
        let n = numel(&d, &t.shape);
        state_b += 2.0 * n * native_bytes(t.dtype); // read + write once per step
        if role == "params" {
            params += n;
        }
    }
    let env_per_step = spec.env_per_step.max(1) as f64;
    // experience written once per env step: obs features + action, reward, logp, value (f32) + done (1 byte)
    let n_env = ps(spec, "n_env").unwrap_or(1.0);
    let obs_feat = spec.step_fns.iter().flat_map(|f| f.outputs.iter()).find(|o| o.role.as_deref() == Some("obs"))
        .map(|o| numel(&d, &o.shape) / n_env).unwrap_or(0.0);
    if obs_feat == 0.0 {
        notes.push("ideal: no obs-role output found; experience bytes count action/reward/logp/value/done only".into());
    }
    let exp_b = env_per_step * (4.0 * (obs_feat + 4.0) + 1.0);
    let bytes = state_b + exp_b;
    let epochs = ps(spec, "epochs").unwrap_or(1.0);
    let n_updates = epochs * ps(spec, "n_mb").unwrap_or(1.0);
    let flops = env_per_step * 2.0 * params + epochs * env_per_step * 6.0 * params + n_updates * 10.0 * params;
    let depth = spec.network.as_ref().and_then(|n| n.get("actor")).and_then(|a| a.as_sequence())
        .map(|s| s.iter().filter(|x| x.get("linear").is_some()).count()).filter(|n| *n > 0).unwrap_or(3) as f64;
    let stages = match ps(spec, "t_len") {
        Some(t) => t * (depth + 1.0) + t.log2().ceil() + n_updates * (2.0 * depth + 1.0),
        None => {
            notes.push("ideal: no t_len in problem_size; one dependent stage assumed".into());
            1.0
        }
    };
    // cheapest sync any implementation can use for a dependent stage (block barrier if the step fits one block)
    let stage_us = [ce.stage_us, ce.block_stage_us].into_iter().filter(|x| *x > 0.0).fold(f64::INFINITY, f64::min);
    let stage_us = if stage_us.is_finite() { stage_us } else { 0.0 };
    let launches = 1.0; // the whole step as one persistent kernel / one graph launch
    let t_bytes = bytes / (ce.dram_gbs * 1e9);
    let t_flops = flops / (ce.bf16_tflops.max(ce.fp32_tflops) * 1e12);
    let t_stages = (launches * ce.launch_us + stages * stage_us) * 1e-6;
    let min = t_bytes.max(t_flops).max(t_stages);
    let bound = if min == t_stages { "latency" } else if min == t_flops { "compute" } else { "memory" };
    json!({"min_step_s": min, "bound": bound, "bytes": bytes, "flops": flops, "stages": stages, "stage_us": stage_us,
        "launches": launches, "launch_us": ce.launch_us,
        "bytes_detail": {"persistent_state_rw": state_b, "experience_written": exp_b},
        "terms_us": {"bytes": t_bytes * 1e6, "flops": t_flops * 1e6, "stages": t_stages * 1e6},
        "assumes": "one launch for the whole step; only persistent state (read+written once), experience (written once), necessary FLOPs and irreducible dependent stages at the cheapest on-chip sync; everything else on-chip"})
}

/// Launches per training step of every kernel (the `order` expanded with its repeat counts).
pub fn launches(c: &Contract) -> Res<BTreeMap<String, f64>> {
    fn walk(c: &Contract, s: &[Step], mult: f64, out: &mut BTreeMap<String, f64>) -> Res {
        for x in s {
            match x {
                Step::Kernel(k) => *out.entry(k.clone()).or_default() += mult,
                Step::Repeat(r) => walk(c, &r.body, mult * c.eval(&r.repeat)?, out)?,
            }
        }
        Ok(())
    }
    let mut out = BTreeMap::new();
    walk(c, &c.order, 1.0, &mut out)?;
    Ok(out)
}

/// Design lower bound per contract kernel.
pub fn design(c: &Contract, ce: &Ceil) -> Res<(Vec<KernelBound>, f64, f64)> {
    let launch_us = ce.launch_us;
    let n = launches(c)?;
    let mut ks = vec![];
    let mut total_launches = 0.0;
    for k in &c.kernels {
        let l = n.get(&k.name).copied().unwrap_or(0.0);
        if l == 0.0 {
            continue; // setup-only kernel: runs once before training, not part of a step
        }
        let bytes = match &k.bytes {
            Some(b) => c.eval(b)?,
            None => {
                let mut s = 0.0;
                for b in k.reads.iter().chain(&k.writes) {
                    if let Some(buf) = c.buffer(b) {
                        s += c.numel(buf)? as f64 * buf.dtype.bytes() as f64;
                    }
                }
                s
            }
        };
        let flops = k.flops.as_ref().map(|f| c.eval(f)).transpose()?.unwrap_or(0.0);
        let peak = if k.slot == "mlp" { ce.bf16_tflops } else { ce.fp32_tflops };
        let tb = bytes / (ce.dram_gbs * 1e9) * 1e6;
        let tf = flops / (peak * 1e12) * 1e6;
        let tl = launch_us; // each launch is one dependent stage
        let per = tb.max(tf).max(tl);
        let bound = if per == tl { "latency" } else if per == tf { "compute" } else { "memory" };
        total_launches += l;
        ks.push(KernelBound { kernel: k.name.clone(), module: k.module.clone(), flops: flops * l, bytes: bytes * l, min_time_us: per * l, bound: bound.into() });
    }
    let sum_us: f64 = ks.iter().map(|k| k.min_time_us).sum();
    Ok((ks, sum_us * 1e-6, total_launches))
}

/// Design bound of one implementation, never below the ideal bound (any implementation obeys it).
/// Returns (design_s, floored_by_ideal).
pub fn design_floor(kernel_sum_s: f64, ideal_s: f64) -> (f64, bool) {
    if kernel_sum_s > 0.0 && kernel_sum_s < ideal_s { (ideal_s, true) } else { (kernel_sum_s, false) }
}

pub fn run(env: &Env, a: &SolArgs) -> Res<Outcome> {
    let sp = env.path(&a.spec);
    if !sp.exists() {
        return Ok(Outcome::fail(&format!("no spec at {}", a.spec.display()), "run `tfa baseline --entry \"<cmd>\"` first"));
    }
    let spec = Spec::load(&sp)?;
    let mut notes = vec![];
    let mut ce = ceilings(env, &a.gpu, &mut notes);
    let probe = if a.gpu == "auto" && matches!(ce.source.as_str(), "measured" | "cached") {
        let force = std::env::var("FTA_SOL_REMEASURE").is_ok_and(|v| v == "1");
        match latency_with(&cache_dir(), &ce.name, force) {
            Ok(v) => Some(v),
            Err(e) => {
                notes.push(e);
                None
            }
        }
    } else {
        None
    };
    apply_latency(&mut ce, probe, &mut notes);
    let id = ideal(&spec, &ce, &mut notes);
    let min_step_s = id["min_step_s"].as_f64().unwrap_or(0.0);
    let eps = spec.env_per_step.max(1) as f64;
    let contract_path = a.contract.clone().map(|p| env.path(p)).or_else(|| Some(env.path(crate::native_cli::paths::CONTRACT)).filter(|p| p.exists()));
    let (kernels, design_sum_s, n_launch) = match &contract_path {
        Some(p) => design(&Contract::load(p)?, &ce)?,
        None => {
            notes.push("no contract: design bound skipped (run again after the planner writes native/contract.yaml)".into());
            (vec![], 0.0, 0.0)
        }
    };
    let (design_s, floored) = design_floor(design_sum_s, min_step_s);
    if floored {
        notes.push(format!("design: kernel sum {:.1} us < ideal {:.1} us; design floored to ideal", design_sum_s * 1e6, min_step_s * 1e6));
    }
    let speed: Option<Speed> = crate::result_types::load(&env.path(&a.speed)).ok();
    let base = speed.as_ref().map(|s| s.env_steps_per_s).filter(|v| *v > 0.0);
    let max_eps = if min_step_s > 0.0 { eps / min_step_s } else { 0.0 };
    let rep = SolReport {
        device: Device { name: ce.name.clone(), sm: ce.sm, peak_bw_gbs: ce.dram_gbs, peak_tflops_fp32: ce.fp32_tflops, peak_tflops_bf16: ce.bf16_tflops },
        per_step: Cost { flops: id["flops"].as_f64().unwrap_or(0.0), bytes: id["bytes"].as_f64().unwrap_or(0.0) },
        per_env_step: Cost { flops: id["flops"].as_f64().unwrap_or(0.0) / eps, bytes: id["bytes"].as_f64().unwrap_or(0.0) / eps },
        min_step_s,
        max_env_steps_per_s: max_eps,
        baseline_env_steps_per_s: base,
        max_speedup_x: base.map(|b| max_eps / b),
        kernels,
        notes: notes.clone(),
    };
    let mut v = serde_json::to_value(&rep).map_err(|e| e.to_string())?;
    let design_eps = if design_s > 0.0 { eps / design_s } else { 0.0 };
    v["design_min_step_s"] = json!(design_s);
    v["design_max_env_steps_per_s"] = json!(design_eps);
    v["design_speedup_x"] = json!(base.filter(|_| design_s > 0.0).map(|b| design_eps / b));
    v["design"] = json!({"launches_per_step": n_launch, "launch_us": ce.launch_us,
        "kernel_sum_s": design_sum_s, "floored_by_ideal": floored,
        "rule": "max(ideal, sum over kernels of launches x max(bytes/BW, flops/peak, launch latency))", "contract": contract_path.as_ref().map(|p| p.display().to_string())});
    // calibrated prediction (end measurements of earlier builds on this GPU, see gap::calibrate)
    if let Some(p) = &contract_path {
        let c = Contract::load(p)?;
        let mut pred = 0.0;
        for k in v["kernels"].as_array_mut().into_iter().flatten() {
            let name = k["kernel"].as_str().unwrap_or("").to_string();
            let slot = c.kernels.iter().find(|x| x.name == name).map(|x| x.slot.clone()).filter(|s| !s.is_empty());
            let (us, r) = crate::gap::predict(&ce.name, slot.as_deref(), k["min_time_us"].as_f64().unwrap_or(0.0));
            k["predicted_us"] = json!(us);
            k["calib_ratio"] = json!(r);
            pred += us;
        }
        v["predicted_step_us"] = json!(pred);
    }
    v["ideal"] = id.clone();
    v["latency"] = json!({"launch_us": ce.launch_us, "stage_us": ce.stage_us, "source": ce.latency_source, "probe": ce.latency,
        "block_stage_us": ce.block_stage_us,
        "rule": "design: one graph node per contract launch; ideal: one launch + one cheapest on-chip sync per dependent stage"});
    v["ceilings"] = json!({"gpu": ce.name, "source": ce.source, "dram_gbs": ce.dram_gbs, "fp32_tflops": ce.fp32_tflops, "bf16_tflops": ce.bf16_tflops});
    v["goal"] = json!("both bounds are targets to go below where the design allows; correctness (tfa verify) is the only gate");
    let out = env.path(&a.out);
    write_json(&out, &v)?;
    let mut text = format!("SOL on {} ({}: {:.0} GB/s, {:.1} TFLOPS fp32; latency {}: {:.2} us/launch, {:.2} us/stage)\n",
        ce.name, ce.source, ce.dram_gbs, ce.fp32_tflops, ce.latency_source, ce.launch_us, ce.stage_us);
    text += &format!("ideal  >= {:.1} us/step ({} bound) -> {:.3e} env-steps/s\n", min_step_s * 1e6, id["bound"].as_str().unwrap_or(""), max_eps);
    if design_s > 0.0 {
        text += &format!("design >= {:.1} us/step ({} launches) -> {:.3e} env-steps/s\n", design_s * 1e6, n_launch, design_eps);
        let mut top = rep.kernels.clone();
        top.sort_by(|a, b| b.min_time_us.total_cmp(&a.min_time_us));
        text += &format!("top: {}\n", top.iter().take(3).map(|k| format!("{} {:.0} us ({})", k.kernel, k.min_time_us, k.bound)).collect::<Vec<_>>().join(", "));
    }
    if let Some(p) = v["predicted_step_us"].as_f64().filter(|p| *p > 0.0 && design_s > 0.0) {
        text += &format!("predicted (calibrated on this GPU) {:.1} us/step\n", p);
    }
    if let Some(b) = base {
        text += &format!("baseline {:.3e} env-steps/s: ideal headroom {:.0}x{}\n", b, max_eps / b,
            if design_s > 0.0 { format!(", design headroom {:.0}x", design_eps / b) } else { String::new() });
    }
    for n in notes.iter().take(2) {
        text += &format!("note: {n}\n");
    }
    text += &format!("-> {}", a.out.display());
    Ok(Outcome::info(v, text))
}

/// Dependent-stage latency probe: CUDA driver API loaded at run time (own FFI: LoadLibrary/GetProcAddress or
/// dlopen/dlsym, so the harness builds and runs without CUDA), hand-written PTX JIT-compiled by the driver
/// (no nvcc). Measures, on device 0:
/// - `graph_node_us`: 1000 dependent empty kernels captured into one graph, per node (best of 5)
/// - `eager_launch_us`: the same launches without a graph, per launch
/// - `grid_sync_us`: one software grid barrier in a persistent kernel (one block per SM), per barrier
/// - `block_stage_us`: one `bar.sync` + shared-memory round trip inside one block, per stage
mod probe {
    use crate::util::Res;
    use serde_json::{json, Value as J};
    use std::ffi::{c_char, c_int, c_uint, c_void, CString};

    const PTX: &str = r#"
.version 6.0
.target sm_52
.address_size 64
.visible .entry k_empty() { ret; }
.visible .entry k_block(.param .u64 out, .param .u32 n) {
 .reg .u64 %rd<6>; .reg .u32 %r<12>; .reg .pred %p<3>;
 .shared .align 4 .b32 sm[256];
 ld.param.u64 %rd1, [out]; ld.param.u32 %r1, [n];
 mov.u32 %r2, %tid.x; mov.u32 %r3, 0; mov.u32 %r4, 0;
 mov.u32 %r5, sm; shl.b32 %r6, %r2, 2; add.u32 %r6, %r5, %r6;
 add.u32 %r7, %r2, 1; and.b32 %r7, %r7, 255; shl.b32 %r7, %r7, 2; add.u32 %r7, %r5, %r7;
 bar.sync 0; mov.u64 %rd2, %globaltimer;
L: setp.ge.u32 %p1, %r3, %r1; @%p1 bra E;
 st.shared.u32 [%r6], %r4; bar.sync 0; ld.shared.u32 %r4, [%r7]; add.u32 %r4, %r4, 1; bar.sync 0;
 add.u32 %r3, %r3, 1; bra L;
E: mov.u64 %rd3, %globaltimer; setp.ne.u32 %p2, %r2, 0; @%p2 bra X;
 sub.u64 %rd4, %rd3, %rd2; st.global.u64 [%rd1], %rd4; st.global.u32 [%rd1+8], %r4;
X: ret; }
.visible .entry k_grid(.param .u64 out, .param .u64 cnt, .param .u32 n, .param .u32 nb) {
 .reg .u64 %rd<6>; .reg .u32 %r<12>; .reg .pred %p<4>;
 ld.param.u64 %rd1, [out]; ld.param.u64 %rd5, [cnt]; ld.param.u32 %r1, [n]; ld.param.u32 %r8, [nb];
 mov.u32 %r2, %tid.x; mov.u32 %r9, %ctaid.x; mov.u32 %r3, 0;
 bar.sync 0; mov.u64 %rd2, %globaltimer;
L: setp.ge.u32 %p1, %r3, %r1; @%p1 bra E;
 setp.ne.u32 %p2, %r2, 0; @%p2 bra B;
 membar.gl; atom.global.add.u32 %r4, [%rd5], 1;
 add.u32 %r5, %r3, 1; mul.lo.u32 %r5, %r5, %r8;
S: ld.volatile.global.u32 %r6, [%rd5]; setp.lt.u32 %p3, %r6, %r5; @%p3 bra S;
B: bar.sync 0; add.u32 %r3, %r3, 1; bra L;
E: mov.u64 %rd3, %globaltimer; or.b32 %r10, %r2, %r9; setp.ne.u32 %p2, %r10, 0; @%p2 bra X;
 sub.u64 %rd4, %rd3, %rd2; st.global.u64 [%rd1], %rd4;
X: ret; }
"#;

    #[cfg(windows)]
    mod dl {
        use std::ffi::{c_char, c_void};
        extern "system" {
            fn LoadLibraryA(name: *const c_char) -> *mut c_void;
            fn GetProcAddress(h: *mut c_void, name: *const c_char) -> *mut c_void;
        }
        pub const LIB: &str = "nvcuda.dll";
        pub unsafe fn open(n: *const c_char) -> *mut c_void { LoadLibraryA(n) }
        pub unsafe fn sym(h: *mut c_void, n: *const c_char) -> *mut c_void { GetProcAddress(h, n) }
    }
    #[cfg(not(windows))]
    mod dl {
        use std::ffi::{c_char, c_int, c_void};
        #[link(name = "dl")]
        extern "C" {
            fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
            fn dlsym(h: *mut c_void, name: *const c_char) -> *mut c_void;
        }
        pub const LIB: &str = "libcuda.so.1";
        pub unsafe fn open(n: *const c_char) -> *mut c_void { dlopen(n, 2) }
        pub unsafe fn sym(h: *mut c_void, n: *const c_char) -> *mut c_void { dlsym(h, n) }
    }

    type P = *mut c_void;
    struct Cu(P);
    impl Cu {
        fn f(&self, names: &[&str]) -> Res<P> {
            for n in names {
                let c = CString::new(*n).unwrap();
                let p = unsafe { dl::sym(self.0, c.as_ptr()) };
                if !p.is_null() {
                    return Ok(p);
                }
            }
            Err(format!("latency probe: {} missing in {}", names[0], dl::LIB))
        }
    }
    fn ck(r: c_int, what: &str) -> Res {
        if r == 0 { Ok(()) } else { Err(format!("latency probe: {what}: CUresult {r}")) }
    }
    macro_rules! cu {
        ($cu:expr, $ty:ty, $($n:literal),+) => {{ let p = $cu.f(&[$($n),+])?; unsafe { std::mem::transmute::<P, $ty>(p) } }};
    }

    pub fn measure() -> Res<J> {
        let lib = CString::new(dl::LIB).unwrap();
        let h = unsafe { dl::open(lib.as_ptr()) };
        if h.is_null() {
            return Err(format!("latency probe: {} not loadable (no NVIDIA driver)", dl::LIB));
        }
        let cu = Cu(h);
        type F0 = unsafe extern "system" fn(c_uint) -> c_int;
        let init = cu!(cu, F0, "cuInit");
        let dev_get = cu!(cu, unsafe extern "system" fn(*mut c_int, c_int) -> c_int, "cuDeviceGet");
        let dev_name = cu!(cu, unsafe extern "system" fn(*mut c_char, c_int, c_int) -> c_int, "cuDeviceGetName");
        let dev_attr = cu!(cu, unsafe extern "system" fn(*mut c_int, c_int, c_int) -> c_int, "cuDeviceGetAttribute");
        let ctx_retain = cu!(cu, unsafe extern "system" fn(*mut P, c_int) -> c_int, "cuDevicePrimaryCtxRetain");
        let ctx_set = cu!(cu, unsafe extern "system" fn(P) -> c_int, "cuCtxSetCurrent");
        let mod_load = cu!(cu, unsafe extern "system" fn(*mut P, *const c_void) -> c_int, "cuModuleLoadData");
        let mod_fn = cu!(cu, unsafe extern "system" fn(*mut P, P, *const c_char) -> c_int, "cuModuleGetFunction");
        let mem_alloc = cu!(cu, unsafe extern "system" fn(*mut u64, usize) -> c_int, "cuMemAlloc_v2");
        let mem_free = cu!(cu, unsafe extern "system" fn(u64) -> c_int, "cuMemFree_v2");
        let dtoh = cu!(cu, unsafe extern "system" fn(*mut c_void, u64, usize) -> c_int, "cuMemcpyDtoH_v2");
        let memset = cu!(cu, unsafe extern "system" fn(u64, c_uint, usize) -> c_int, "cuMemsetD32_v2");
        let stream_create = cu!(cu, unsafe extern "system" fn(*mut P, c_uint) -> c_int, "cuStreamCreate");
        let stream_sync = cu!(cu, unsafe extern "system" fn(P) -> c_int, "cuStreamSynchronize");
        let ev_create = cu!(cu, unsafe extern "system" fn(*mut P, c_uint) -> c_int, "cuEventCreate");
        let ev_record = cu!(cu, unsafe extern "system" fn(P, P) -> c_int, "cuEventRecord");
        let ev_sync = cu!(cu, unsafe extern "system" fn(P) -> c_int, "cuEventSynchronize");
        let ev_elapsed = cu!(cu, unsafe extern "system" fn(*mut f32, P, P) -> c_int, "cuEventElapsedTime_v2", "cuEventElapsedTime");
        let launch = cu!(cu, unsafe extern "system" fn(P, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, P, *mut *mut c_void, *mut *mut c_void) -> c_int, "cuLaunchKernel");
        let cap_begin = cu!(cu, unsafe extern "system" fn(P, c_int) -> c_int, "cuStreamBeginCapture_v2", "cuStreamBeginCapture");
        let cap_end = cu!(cu, unsafe extern "system" fn(P, *mut P) -> c_int, "cuStreamEndCapture");
        let g_inst = cu!(cu, unsafe extern "system" fn(*mut P, P, u64) -> c_int, "cuGraphInstantiateWithFlags");
        let g_launch = cu!(cu, unsafe extern "system" fn(P, P) -> c_int, "cuGraphLaunch");
        unsafe {
            ck(init(0), "cuInit")?;
            let mut dev = 0;
            ck(dev_get(&mut dev, 0), "cuDeviceGet")?;
            let mut name = [0 as c_char; 256];
            ck(dev_name(name.as_mut_ptr(), 255, dev), "cuDeviceGetName")?;
            let gpu = std::ffi::CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let mut sms = 0;
            ck(dev_attr(&mut sms, 16, dev), "SM count")?;
            let mut ctx: P = std::ptr::null_mut();
            ck(ctx_retain(&mut ctx, dev), "primary context")?;
            ck(ctx_set(ctx), "cuCtxSetCurrent")?;
            let ptx = CString::new(PTX).unwrap();
            let mut m: P = std::ptr::null_mut();
            ck(mod_load(&mut m, ptx.as_ptr() as *const c_void), "PTX JIT")?;
            let get = |n: &str| -> Res<P> {
                let mut f: P = std::ptr::null_mut();
                let c = CString::new(n).unwrap();
                ck(mod_fn(&mut f, m, c.as_ptr()), n)?;
                Ok(f)
            };
            let (k_empty, k_block, k_grid) = (get("k_empty")?, get("k_block")?, get("k_grid")?);
            let (mut out, mut cnt) = (0u64, 0u64);
            ck(mem_alloc(&mut out, 64), "alloc")?;
            ck(mem_alloc(&mut cnt, 64), "alloc")?;
            let mut st: P = std::ptr::null_mut();
            ck(stream_create(&mut st, 1), "stream")?;
            let (mut e0, mut e1): (P, P) = (std::ptr::null_mut(), std::ptr::null_mut());
            ck(ev_create(&mut e0, 0), "event")?;
            ck(ev_create(&mut e1, 0), "event")?;
            let empty = || ck(launch(k_empty, 1, 1, 1, 32, 1, 1, 0, st, std::ptr::null_mut(), std::ptr::null_mut()), "launch");
            let timed = |body: &dyn Fn() -> Res| -> Res<f64> {
                ck(ev_record(e0, st), "record")?;
                body()?;
                ck(ev_record(e1, st), "record")?;
                ck(ev_sync(e1), "sync")?;
                let mut ms = 0f32;
                ck(ev_elapsed(&mut ms, e0, e1), "elapsed")?;
                Ok(ms as f64 * 1e3)
            };
            const N: usize = 1000;
            for _ in 0..50 {
                empty()?;
            }
            let mut eager = f64::MAX;
            for _ in 0..3 {
                eager = eager.min(timed(&|| { for _ in 0..N { empty()?; } Ok(()) })? / N as f64);
            }
            ck(cap_begin(st, 2), "capture")?;
            for _ in 0..N {
                empty()?;
            }
            let mut g: P = std::ptr::null_mut();
            ck(cap_end(st, &mut g), "end capture")?;
            let mut ge: P = std::ptr::null_mut();
            ck(g_inst(&mut ge, g, 0), "instantiate")?;
            timed(&|| ck(g_launch(ge, st), "graph launch"))?;
            let mut node = f64::MAX;
            for _ in 0..5 {
                node = node.min(timed(&|| ck(g_launch(ge, st), "graph launch"))? / N as f64);
            }
            let per_iter = |k: P, grid: u32, block: u32, iters: u32, grid_args: bool| -> Res<f64> {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    ck(memset(cnt, 0, 1), "memset")?;
                    let (mut o, mut c, mut n, mut nb) = (out, cnt, iters, sms as u32);
                    let mut a: Vec<*mut c_void> = if grid_args {
                        vec![&mut o as *mut _ as _, &mut c as *mut _ as _, &mut n as *mut _ as _, &mut nb as *mut _ as _]
                    } else {
                        vec![&mut o as *mut _ as _, &mut n as *mut _ as _]
                    };
                    ck(launch(k, grid, 1, 1, block, 1, 1, 0, st, a.as_mut_ptr(), std::ptr::null_mut()), "launch")?;
                    ck(stream_sync(st), "sync")?;
                    let mut ns = 0u64;
                    ck(dtoh(&mut ns as *mut u64 as *mut c_void, out, 8), "dtoh")?;
                    best = best.min(ns as f64 / iters as f64);
                }
                Ok(best)
            };
            let blk = per_iter(k_block, 1, 256, 20000, false)?;
            let grd = per_iter(k_grid, sms as u32, 32, 5000, true)?;
            let _ = mem_free(out);
            let _ = mem_free(cnt);
            Ok(json!({"gpu": gpu, "sms": sms, "graph_node_us": node, "eager_launch_us": eager, "grid_sync_us": grd / 1e3,
                "block_stage_us": blk / 1e3, "source": "measured"}))
        }
    }
}
