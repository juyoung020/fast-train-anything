use crate::contract_types::{Contract, Dim, Step};
use crate::native_cli::{Env, SolArgs};
use crate::result_types::{Cost, Device, KernelBound, SolReport, Speed};
use crate::spec_types::Spec;
use crate::util::Outcome;
use crate::util::{write_json, Res};
use serde_json::{json, Value as J};
use std::collections::BTreeMap;

pub const LAUNCH_US: f64 = 2.0;
pub const STAGE_US: f64 = 0.1;
pub const BLOCK_STAGE_US: f64 = 0.03;
pub const FMA_NS: f64 = 1.6;
pub const SHFL_NS: f64 = 8.0;
pub const EX2_NS: f64 = 8.0;
pub const L2_OVER_DRAM: f64 = 2.5;

pub fn cache_dir() -> std::path::PathBuf {
    use std::path::PathBuf;
    if let Ok(p) = std::env::var("FTA_PROF_CACHE") {
        return PathBuf::from(p);
    }
    let base = std::env::var("LOCALAPPDATA").or_else(|_| std::env::var("XDG_CACHE_HOME")).map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join(".cache"));
    base.join("fta-prof")
}

pub fn latency_file(cache: &std::path::Path, gpu: &str) -> std::path::PathBuf {
    let n: String = gpu.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    cache.join("latency").join(format!("{n}.json"))
}

pub fn latency_with(cache: &std::path::Path, gpu: &str, force: bool) -> Res<J> {
    let f = latency_file(cache, gpu);
    if !force {
        if let Some(mut v) = std::fs::read_to_string(&f).ok().and_then(|t| serde_json::from_str::<J>(&t).ok()) {
            if v["graph_node_us"].as_f64().is_some() && v["grid_sync_us"].as_f64().is_some() && probe::CHAIN.iter().all(|(k, _)| v[*k].as_f64().is_some()) {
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

const SMS: &[(&str, u32)] = &[
    ("RTX 5090", 170), ("RTX 5080", 84), ("RTX 5070 Ti", 70), ("RTX 5070", 48), ("RTX 4090", 128), ("RTX 4080", 76),
    ("RTX 3090", 82), ("L40S", 142), ("A100", 108), ("H100", 132), ("H200", 132), ("B200", 148),
];

pub fn sm_count(name: &str) -> Option<u32> {
    let n = name.to_lowercase();
    SMS.iter().filter(|p| n.contains(&p.0.to_lowercase())).max_by_key(|p| p.0.len()).map(|p| p.1)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmLimits {
    pub threads: u32,
    pub blocks: u32,
    pub regs: u32,
    pub smem: u64,
    pub l1: u64,
}

pub fn sm_limits(cc: u32) -> SmLimits {
    let (threads, blocks, smem, l1) = match cc {
        70 | 72 => (2048, 32, 96, 128),
        75 => (1024, 16, 64, 96),
        80 | 87 => (2048, 32, 164, 192),
        86 => (1536, 16, 100, 128),
        89 => (1536, 24, 100, 128),
        90 | 100 | 103 => (2048, 32, 228, 256),
        120 | 121 => (1536, 32, 100, 128),
        _ => (1536, 24, 100, 128),
    };
    SmLimits { threads, blocks, regs: 65536, smem: smem * 1024, l1: l1 * 1024 }
}

pub fn blocks_per_sm(lim: &SmLimits, threads: u32, regs: u32, smem: u64) -> u32 {
    let warps = threads.max(1).div_ceil(32);
    let mut b = (lim.threads / (warps * 32)).min(lim.blocks);
    if regs > 0 {
        let per_warp = (regs * 32).div_ceil(256) * 256;
        b = b.min((lim.regs / per_warp) / warps);
    }
    if smem > 0 {
        b = b.min((lim.smem / (smem + 1024)) as u32);
    }
    b
}

#[derive(Debug, Clone, PartialEq)]
pub struct Occ {
    pub threads: u32,
    pub regs: u32,
    pub smem: u64,
    pub blocks: u64,
    pub per_sm: u32,
}

pub fn concurrency(c: &Contract, cc: u32, sms: u32, l2_gbs: f64, measured: Option<&BTreeMap<String, crate::ptxas::KernelRes>>) -> Res<BTreeMap<String, J>> {
    let lim = sm_limits(cc);
    let n = launches(c)?;
    let mut occ: BTreeMap<String, Occ> = BTreeMap::new();
    for k in &c.kernels {
        if k.launch.kind != crate::contract_types::LaunchKind::Kernel {
            continue;
        }
        let r = k.resources.clone().unwrap_or_default();
        let m = measured.and_then(|m| m.get(&k.name));
        let threads = r.threads.or(k.launch.block).unwrap_or(256).max(1);
        let regs = m.map(|m| m.regs).filter(|x| *x > 0).or(r.regs_per_thread).unwrap_or(0);
        let smem = r.smem_bytes.unwrap_or(0).max(m.map(|m| m.smem_bytes as u64).unwrap_or(0));
        let mut over = 1.0;
        for d in &k.launch.over {
            over *= c.eval(d)?;
        }
        let blocks = (over.max(1.0) as u64).div_ceil(threads as u64);
        occ.insert(k.name.clone(), Occ { threads, regs, smem, blocks, per_sm: blocks_per_sm(&lim, threads, regs, smem) });
    }
    let mut out = BTreeMap::new();
    for k in &c.kernels {
        let Some(o) = occ.get(&k.name) else { continue };
        let slots = sms as f64 * o.per_sm as f64;
        let waves = if slots > 0.0 { Some(o.blocks as f64 / slots) } else { None };
        let tail = waves.map(|w| if w <= 0.0 { 0.0 } else { (w.ceil() - w) / w.ceil() * 100.0 });
        let m = measured.and_then(|m| m.get(&k.name));
        let local = m.map(|m| m.local_bytes() as u64);
        let resident = o.per_sm as u64 * o.threads as u64;
        let ws = local.map(|l| l * resident);
        let l1_free = lim.l1.saturating_sub(o.per_sm as u64 * o.smem);
        let l2_us = match (ws, local) {
            (Some(w), Some(l)) if w > l1_free && l > 0 && l2_gbs > 0.0 => {
                let threads_total = o.blocks * o.threads as u64;
                let per = 2.0 * threads_total as f64 * l as f64 / (l2_gbs * 1e9) * 1e6;
                Some(per * n.get(&k.name).copied().unwrap_or(1.0))
            }
            _ => None,
        };
        let others: Vec<&crate::contract_types::Kernel> = c.kernels.iter().filter(|x| x.stream != k.stream && occ.contains_key(&x.name)).collect();
        let co = if others.is_empty() {
            J::Null
        } else {
            let need = (o.per_sm as u64).min(o.blocks.div_ceil(sms.max(1) as u64)) as u32;
            let mut mm = serde_json::Map::new();
            for x in others {
                let q = &occ[&x.name];
                mm.insert(x.name.clone(), json!(co_fits(&lim, o, need, q)));
            }
            J::Object(mm)
        };
        out.insert(k.name.clone(), json!({
            "blocks": o.blocks, "threads_per_block": o.threads, "blocks_per_sm": o.per_sm,
            "waves": waves, "tail_pct": tail, "local_ws_bytes": ws, "l1_free_bytes": l1_free, "spill_bytes": m.map(|m| m.spill_store_bytes + m.spill_load_bytes),
            "l2_roundtrip_bound_us": l2_us, "co_resident": co,
        }));
    }
    Ok(out)
}

fn co_fits(lim: &SmLimits, a: &Occ, need: u32, b: &Occ) -> bool {
    if a.per_sm == 0 || b.per_sm == 0 {
        return false;
    }
    let warps = |o: &Occ| o.threads.div_ceil(32);
    let rw = |o: &Occ| if o.regs > 0 { (o.regs * 32).div_ceil(256) * 256 * warps(o) } else { 0 };
    let threads = need * warps(a) * 32 + warps(b) * 32;
    let regs = need * rw(a) + rw(b);
    let smem = need as u64 * (a.smem + if a.smem > 0 { 1024 } else { 0 }) + b.smem + if b.smem > 0 { 1024 } else { 0 };
    threads <= lim.threads && need + 1 <= lim.blocks && regs <= lim.regs && smem <= lim.smem
}

fn peak(name: &str) -> Option<&'static (&'static str, f64, f64, f64, u32)> {
    let n = name.to_lowercase();
    PEAKS.iter().filter(|p| n.contains(&p.0.to_lowercase())).max_by_key(|p| p.0.len())
}

#[derive(Debug, Clone, Default)]
pub struct Ceil {
    pub name: String,
        pub source: String,
    pub dram_gbs: f64,
    pub fp32_tflops: f64,
    pub bf16_tflops: f64,
    pub sm: u32,
        pub launch_us: f64,
        pub stage_us: f64,
        pub block_stage_us: f64,
        pub latency_source: String,
        pub latency: J,
}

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
        state_b += 2.0 * n * native_bytes(t.dtype);
        if role == "params" {
            params += n;
        }
    }
    let env_per_step = spec.env_per_step.max(1) as f64;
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
        .map(|s| s.iter().filter(|x| x.get("linear").is_some()).count()).filter(|n| *n > 0).unwrap_or(3);
    let hidden = ps(spec, "hidden").unwrap_or_else(|| {
        notes.push("ideal: no hidden in problem_size; 64 assumed for the layer width".into());
        64.0
    });
    let stage_us = [ce.stage_us, ce.block_stage_us].into_iter().filter(|x| *x > 0.0).fold(f64::INFINITY, f64::min);
    let stage_us = if stage_us.is_finite() { stage_us } else { 0.0 };
    let lat = |k: &str, d: f64| ce.latency[k].as_f64().unwrap_or(d) * 1e-3;
    let (fma, shfl, ex2) = (lat("fma_f32_ns", FMA_NS), lat("shfl_ns", SHFL_NS), lat("ex2_ns", EX2_NS));
    if ce.latency["fma_f32_ns"].as_f64().is_none() {
        notes.push(format!("ideal: dependent-op latencies not measured: assumed fma {FMA_NS} ns, shfl {SHFL_NS} ns, ex2 {EX2_NS} ns"));
    }
    let peak_per_us = ce.bf16_tflops.max(ce.fp32_tflops) * 1e6;
    let stage = |work: f64, reduce: f64, act: f64| stage_us + act + (reduce.max(1.0).log2().ceil() * (shfl + fma) + fma).max(work / peak_per_us);
    let ins: Vec<f64> = (0..depth).map(|i| if i == 0 { obs_feat.max(1.0) } else { hidden }).collect();
    let outs: Vec<f64> = (0..depth).map(|i| if i + 1 == depth { 2.0 } else { hidden }).collect();
    let t_len = ps(spec, "t_len");
    let (span_us, stages) = match t_len {
        Some(t) => {
            let per_t: f64 = stage(0.0, 1.0, 0.0) + (0..depth).map(|i| stage(2.0 * n_env * ins[i] * outs[i], ins[i], if i + 1 < depth { ex2 } else { 0.0 })).sum::<f64>();
            let mb = n_env * t / ps(spec, "n_mb").unwrap_or(1.0);
            let fwd: f64 = (0..depth).map(|i| stage(2.0 * mb * ins[i] * outs[i], ins[i], if i + 1 < depth { ex2 } else { 0.0 })).sum();
            let bwd: f64 = (0..depth).map(|i| stage(4.0 * mb * ins[i] * outs[i], outs[i].max(mb), 0.0)).sum();
            let scan = t.log2().ceil();
            (t * per_t + scan * stage(0.0, 1.0, 0.0) + n_updates * (fwd + bwd + stage(10.0 * params, 1.0, 0.0)),
             t * (depth as f64 + 1.0) + scan + n_updates * (2.0 * depth as f64 + 1.0))
        }
        None => {
            notes.push("ideal: no t_len in problem_size; one dependent stage assumed".into());
            (stage(0.0, 1.0, 0.0), 1.0)
        }
    };
    let launches = 1.0;
    let t_bytes = bytes / (ce.dram_gbs * 1e9);
    let t_flops = flops / (ce.bf16_tflops.max(ce.fp32_tflops) * 1e12);
    let t_stages = (launches * ce.launch_us + span_us) * 1e-6;
    let min = t_bytes.max(t_flops).max(t_stages);
    let bound = if min == t_stages { "latency" } else if min == t_flops { "compute" } else { "memory" };
    json!({"min_step_s": min, "bound": bound, "bytes": bytes, "flops": flops, "stages": stages, "stage_us": stage_us, "op_latency_ns": {"fma_f32": fma * 1e3, "shfl": shfl * 1e3, "ex2": ex2 * 1e3},
        "launches": launches, "launch_us": ce.launch_us,
        "bytes_detail": {"persistent_state_rw": state_b, "experience_written": exp_b},
        "terms_us": {"bytes": t_bytes * 1e6, "flops": t_flops * 1e6, "stages": t_stages * 1e6},
        "assumes": "one launch for the whole step; only persistent state (read+written once), experience (written once), necessary FLOPs and irreducible dependent stages in sequence, each at least the cheapest on-chip sync plus the longer of its reduction chain (log2 of the reduced width x (shfl + fma) + fma, measured latencies, ex2 per hidden activation) and its work at the GPU peak; everything else on-chip"})
}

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

pub const DEFAULT_BLOCK: f64 = 256.0;

pub fn loop_candidates(c: &Contract) -> Vec<String> {
    fn walk(c: &Contract, s: &[Step], mult: f64, out: &mut Vec<String>) {
        for x in s {
            if let Step::Repeat(r) = x {
                let n = c.eval(&r.repeat).unwrap_or(1.0);
                let ks: Vec<&crate::contract_types::Kernel> = r.body.iter().filter_map(|b| if let Step::Kernel(k) = b { c.kernel(k) } else { None }).collect();
                let nested = r.body.iter().any(|b| matches!(b, Step::Repeat(_)));
                let one_block = |k: &&crate::contract_types::Kernel| {
                    let over: f64 = k.launch.over.iter().map(|d| c.eval(d).unwrap_or(f64::INFINITY)).product();
                    k.launch.kind == crate::contract_types::LaunchKind::Kernel && over <= k.launch.block.map(|b| b as f64).unwrap_or(DEFAULT_BLOCK)
                };
                if !nested && !ks.is_empty() && n > 1.0 && ks.iter().all(one_block) {
                    let name = r.name.clone().unwrap_or_else(|| format!("{:?}", r.repeat));
                    out.push(format!("P4: repeat `{name}` launches {} {} times per step ({:.0} launches) and each fits one block: fuse the body into one kernel with `loop: <the repeat dim>` and drop the repeat, so state and read-only weights stay in shared memory or registers across iterations",
                        ks.iter().map(|k| k.name.as_str()).collect::<Vec<_>>().join(", "), n, n * mult * ks.len() as f64));
                }
                walk(c, &r.body, mult * n, out);
            }
        }
    }
    let mut out = vec![];
    walk(c, &c.order, 1.0, &mut out);
    out
}

pub fn design(c: &Contract, ce: &Ceil) -> Res<(Vec<KernelBound>, f64, f64)> {
    let launch_us = ce.launch_us;
    let n = launches(c)?;
    let mut ks = vec![];
    let mut total_launches = 0.0;
    for k in &c.kernels {
        let l = n.get(&k.name).copied().unwrap_or(0.0);
        if l == 0.0 {
            continue;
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
        let tl = launch_us;
        let per = tb.max(tf).max(tl);
        let bound = if per == tl { "latency" } else if per == tf { "compute" } else { "memory" };
        total_launches += l;
        ks.push(KernelBound { kernel: k.name.clone(), module: k.module.clone(), flops: flops * l, bytes: bytes * l, min_time_us: per * l, bound: bound.into(), launches_per_step: l });
    }
    let sum_us: f64 = ks.iter().map(|k| k.min_time_us).sum();
    Ok((ks, sum_us * 1e-6, total_launches))
}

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
    if let Some(p) = &contract_path {
        let c = Contract::load(p)?;
        let lc = loop_candidates(&c);
        v["design"]["loop_candidates"] = json!(lc);
        notes.splice(0..0, lc);
        let mut pred = 0.0;
        for k in v["kernels"].as_array_mut().into_iter().flatten() {
            let name = k["kernel"].as_str().unwrap_or("").to_string();
            let slot = c.kernels.iter().find(|x| x.name == name).map(|x| x.slot.clone()).filter(|s| !s.is_empty());
            pred += crate::calib::annotate(k, &ce.name, slot.as_deref());
        }
        let floor_us = id["min_step_s"].as_f64().unwrap_or(0.0) * 1e6;
        if pred > 0.0 && pred < floor_us {
            let f = floor_us / pred;
            for k in v["kernels"].as_array_mut().into_iter().flatten() {
                for key in ["min_time_us", "predicted_us"] {
                    if let Some(x) = k[key].as_f64() {
                        k[key] = json!(x * f);
                    }
                }
                k["floored_by_ideal"] = json!(true);
            }
        }
        v["predicted_step_us"] = json!(pred.max(floor_us));
        v["predicted_floored_by_ideal"] = json!(pred < floor_us);
        let measured = crate::ptxas::load(&env.project);
        if crate::ptxas::stale(&env.project) {
            let msg = format!("{} missing or older than native/**/*.cu: run `tfa native resources` after the build", crate::ptxas::RESOURCES);
            if let Some(a) = v["notes"].as_array_mut() { a.push(json!(msg)); }
            notes.push(msg);
        }
        let sms = ce.latency["sms"].as_u64().map(|x| x as u32).filter(|x| *x > 0).or_else(|| sm_count(&ce.name)).unwrap_or(0);
        let l2_gbs = ce.dram_gbs * L2_OVER_DRAM;
        let conc = concurrency(&c, ce.sm, sms, l2_gbs, measured.as_ref())?;
        for k in v["kernels"].as_array_mut().into_iter().flatten() {
            let name = k["kernel"].as_str().unwrap_or("").to_string();
            let row = conc.get(&name).cloned().unwrap_or(J::Null);
            for f in ["waves", "tail_pct", "local_ws_bytes", "l1_free_bytes", "spill_bytes", "l2_roundtrip_bound_us", "co_resident", "blocks", "blocks_per_sm"] {
                k[f] = row[f].clone();
            }
        }
        v["concurrency"] = json!({"sms": sms, "cc": ce.sm, "l2_gbs": l2_gbs, "resources": if measured.is_some() { crate::ptxas::RESOURCES } else { "declared" },
            "rule": "waves = blocks / (SMs x resident blocks per SM from regs/smem/threads); tail_pct = idle share of the last wave; local_ws = (stack + spill stores) x resident threads per SM; above free L1 -> l2_roundtrip_bound_us = 2 x threads x local bytes / L2 BW per launch"});
    }
    v["ideal"] = id.clone();
    v["latency"] = json!({"launch_us": ce.launch_us, "stage_us": ce.stage_us, "source": ce.latency_source, "probe": ce.latency,
        "block_stage_us": ce.block_stage_us,
        "rule": "design: one graph node per contract launch; ideal: one launch + one cheapest on-chip sync per dependent stage"});
    v["ceilings"] = json!({"gpu": ce.name, "source": ce.source, "dram_gbs": ce.dram_gbs, "fp32_tflops": ce.fp32_tflops, "bf16_tflops": ce.bf16_tflops});
    v["goal"] = json!("the first measured build reaches at least 100x a CPU reference or 10x a PyTorch GPU reference, starting at the ideal bound; later rounds go below both bounds where the design allows");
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
    if design_s > 0.0 {
        text += &crate::calib::sol_line(&v);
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

    pub const CHAIN: [(&str, &str); 5] = [
        ("fma_f32_ns", "fma.rn.f32 %f1, %f1, %f2, %f3;"),
        ("fma_f64_ns", "fma.rn.f64 %fd1, %fd1, %fd2, %fd3;"),
        ("ex2_ns", "ex2.approx.ftz.f32 %f1, %f1;"),
        ("shfl_ns", "shfl.sync.bfly.b32 %r8, %r8, 1, 31, -1;"),
        ("lds_ns", "ld.shared.u32 %r7, [%r7];"),
    ];
    pub const UNROLL: u32 = 16;

    fn chain_ptx() -> String {
        let mut s = String::new();
        for (i, (_, op)) in CHAIN.iter().enumerate() {
            s += &format!(r#".visible .entry k_chain{i}(.param .u64 out, .param .u32 n) {{
 .reg .u64 %rd<6>; .reg .u32 %r<12>; .reg .pred %p<3>; .reg .f32 %f<4>; .reg .f64 %fd<4>;
 .shared .align 4 .b32 sm[32];
 ld.param.u64 %rd1, [out]; ld.param.u32 %r1, [n];
 mov.u32 %r2, %tid.x; mov.u32 %r3, 0;
 cvt.rn.f32.u32 %f1, %r2; mov.f32 %f2, 0f3F7FFFFF; mov.f32 %f3, 0f3A83126F;
 cvt.rn.f64.u32 %fd1, %r2; mov.f64 %fd2, 0d3FEFFFFFFFFFFFFF; mov.f64 %fd3, 0d3F50624DD2F1A9FC;
 mov.u32 %r4, sm; shl.b32 %r5, %r2, 2; add.u32 %r6, %r4, %r5; st.shared.u32 [%r6], %r6; mov.u32 %r7, %r6; mov.u32 %r8, %r2;
 bar.sync 0; mov.u64 %rd2, %globaltimer;
L: setp.ge.u32 %p1, %r3, %r1; @%p1 bra E;
{body}
 add.u32 %r3, %r3, 1; bra L;
E: mov.u64 %rd3, %globaltimer; setp.ne.u32 %p2, %r2, 0; @%p2 bra X;
 sub.u64 %rd4, %rd3, %rd2; st.global.u64 [%rd1], %rd4;
 mov.b32 %r9, %f1; st.global.u32 [%rd1+8], %r9; st.global.f64 [%rd1+16], %fd1; st.global.u32 [%rd1+24], %r7; st.global.u32 [%rd1+28], %r8;
X: ret; }}
"#, body = (0..UNROLL).map(|_| format!(" {op}\n")).collect::<String>());
        }
        s
    }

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
        let coop = cu!(cu, unsafe extern "system" fn(P, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, P, *mut *mut c_void) -> c_int, "cuLaunchCooperativeKernel");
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
            let ptx = CString::new(format!("{PTX}{}", chain_ptx())).unwrap();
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
                    if grid_args {
                        ck(coop(k, grid, 1, 1, block, 1, 1, 0, st, a.as_mut_ptr()), "cooperative launch")?;
                    } else {
                        ck(launch(k, grid, 1, 1, block, 1, 1, 0, st, a.as_mut_ptr(), std::ptr::null_mut()), "launch")?;
                    }
                    ck(stream_sync(st), "sync")?;
                    let mut ns = 0u64;
                    ck(dtoh(&mut ns as *mut u64 as *mut c_void, out, 8), "dtoh")?;
                    best = best.min(ns as f64 / iters as f64);
                }
                Ok(best)
            };
            let blk = per_iter(k_block, 1, 256, 20000, false)?;
            let grd = per_iter(k_grid, sms as u32, 32, 5000, true)?;
            let mut chain = serde_json::Map::new();
            for (i, (key, _)) in CHAIN.iter().enumerate() {
                let ns = per_iter(get(&format!("k_chain{i}"))?, 1, 32, 20000, false)? / UNROLL as f64;
                chain.insert(key.to_string(), json!(ns));
            }
            let _ = mem_free(out);
            let _ = mem_free(cnt);
            let mut v = json!({"gpu": gpu, "sms": sms, "graph_node_us": node, "eager_launch_us": eager, "grid_sync_us": grd / 1e3,
                "block_stage_us": blk / 1e3, "source": "measured"});
            v.as_object_mut().unwrap().extend(chain);
            Ok(v)
        }
    }
}

#[cfg(test)]
mod conc_tests {
    use super::*;
    use crate::ptxas::KernelRes;

    fn contract() -> Contract {
        Contract::parse(r#"
dims: {n: 71680, m: 1024}
buffers:
  - {name: x, shape: [n], dtype: f32, layout: soa, owner_module: sim, lifetime: persistent}
  - {name: y, shape: [m], dtype: f32, layout: soa, owner_module: algo, lifetime: persistent}
kernels:
  - {name: sim, module: sim, slot: s, reads: [x], writes: [x], launch: {over: [n], block: 256}, resources: {regs_per_thread: 32}}
  - {name: fat, module: algo, slot: s, stream: aux, reads: [y], writes: [y], launch: {over: [m], block: 1024}, resources: {regs_per_thread: 64, smem_bytes: 65536}}
  - {name: small, module: algo, slot: s, stream: aux, reads: [y], writes: [y], launch: {over: [m], block: 128}}
order: [sim, fat, small]
modules: {sim: {dir: sim, owns_files: ["sim/**"]}, algo: {dir: algo, owns_files: ["algo/**"]}}
"#).unwrap()
    }

    #[test]
    fn occupancy_limits() {
        let l = sm_limits(120);
        assert_eq!(blocks_per_sm(&l, 256, 32, 0), 6);
        assert_eq!(blocks_per_sm(&l, 256, 128, 0), 2);
        assert_eq!(blocks_per_sm(&l, 128, 0, 48 * 1024), 2);
        assert_eq!(blocks_per_sm(&l, 32, 0, 0), 32);
    }

    #[test]
    fn waves_tail_and_co_residency() {
        let c = contract();
        let r = concurrency(&c, 120, 70, 2240.0, None).unwrap();
        assert_eq!(r["sim"]["blocks"], 280);
        assert_eq!(r["sim"]["blocks_per_sm"], 6);
        let w = r["sim"]["waves"].as_f64().unwrap();
        assert!((w - 280.0 / 420.0).abs() < 1e-9);
        assert!((r["sim"]["tail_pct"].as_f64().unwrap() - (1.0 - w) * 100.0).abs() < 1e-9);
        assert!(r["sim"]["local_ws_bytes"].is_null() && r["sim"]["l2_roundtrip_bound_us"].is_null());
        assert_eq!(r["sim"]["co_resident"]["small"], true);
        assert_eq!(r["fat"]["co_resident"]["sim"], false);
        assert!(r["fat"]["co_resident"].get("small").is_none());
    }

    #[test]
    fn local_memory_spills_to_l2() {
        let c = contract();
        let mut m = BTreeMap::new();
        m.insert("sim".to_string(), KernelRes { regs: 32, stack_bytes: 96, spill_store_bytes: 32, spill_load_bytes: 32, ..Default::default() });
        m.insert("small".to_string(), KernelRes { regs: 16, stack_bytes: 8, ..Default::default() });
        let r = concurrency(&c, 120, 70, 2240.0, Some(&m)).unwrap();
        assert_eq!(r["sim"]["local_ws_bytes"], 128 * 1536);
        let us = r["sim"]["l2_roundtrip_bound_us"].as_f64().unwrap();
        assert!((us - 2.0 * 71680.0 * 128.0 / 2240e9 * 1e6).abs() < 1e-9);
        assert_eq!(r["small"]["local_ws_bytes"], 8 * 1536);
        assert!(r["small"]["l2_roundtrip_bound_us"].is_null());
    }
}
