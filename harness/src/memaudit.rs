use crate::codegen;
use crate::contract_types::{Contract, Dim, Layout};
use crate::native_cli::{paths, Env};
use crate::util::Outcome;
use crate::util::Res;
use clap::Args;
use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use std::path::PathBuf;

pub const ALIGN: u64 = 128;
pub const CONTEXT_MB: f64 = 512.0;
pub const VRAM_FRACTION: f64 = 0.9;

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa native mem-audit` - peak VRAM at the target env count vs device memory, 128-byte alignment of every buffer and SoA stride, measured stream overlap vs sol co_resident")]
pub struct MemAuditArgs {
    #[arg(long, default_value = paths::CONTRACT)]
    pub contract: PathBuf,
    #[arg(help = "target env count (default: the contract's env dim)")]
    #[arg(long)]
    pub envs: Option<u64>,
    #[arg(long, default_value = "n_env")]
    pub env_dim: String,
    #[arg(help = "device memory in MB (default: nvidia-smi)")]
    #[arg(long)]
    pub device_mb: Option<f64>,
    #[arg(long, default_value = paths::SOL)]
    pub sol: PathBuf,
    #[arg(help = "fta-prof Chrome trace of the end measurement")]
    #[arg(long, default_value = ".tfa/final/prof/trace.json")]
    pub trace: PathBuf,
    #[arg(long, default_value = ".tfa/mem_audit.json")]
    pub out: PathBuf,
}

pub fn at_envs(c: &Contract, env_dim: &str, envs: Option<u64>) -> Contract {
    let mut c = c.clone();
    if let Some(n) = envs {
        c.dims.insert(env_dim.to_string(), Dim::N(n as i64));
    }
    c
}

pub fn alignment(c: &Contract, env_dim: &str) -> Res<(Vec<J>, u64)> {
    let (placed, arena) = codegen::layout(c, env_dim)?;
    let mut bad = vec![];
    for p in &placed {
        let es = p.b.dtype.bytes() as u64;
        if p.offset % ALIGN != 0 {
            bad.push(json!({"buffer": p.b.name, "what": "offset", "bytes": p.offset, "rem": p.offset % ALIGN}));
        }
        if matches!(p.b.layout, Layout::Soa | Layout::ColMajor) && p.shape.len() > 1 {
            let stride = p.shape[0] * es;
            if stride % ALIGN != 0 {
                bad.push(json!({"buffer": p.b.name, "what": "soa_stride", "bytes": stride, "rem": stride % ALIGN, "layout": format!("{:?}", p.b.layout).to_lowercase()}));
            }
        }
    }
    Ok((bad, arena))
}

pub fn device_mb() -> Option<f64> {
    if std::env::var("FTA_NO_CUDA").map(|v| v == "1").unwrap_or(false) {
        return None;
    }
    let o = std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"]).output().ok()?;
    String::from_utf8_lossy(&o.stdout).lines().next()?.trim().parse().ok()
}

pub fn trace_kernel(name: &str, kernels: &[String]) -> Option<String> {
    let base = name.split('(').next().unwrap_or(name).trim();
    let base = base.rsplit("::").next().unwrap_or(base);
    let stem = base.strip_suffix("_kernel").unwrap_or(base);
    if kernels.iter().any(|k| k == stem) {
        return Some(stem.to_string());
    }
    kernels.iter().filter(|k| base.starts_with(k.as_str())).max_by_key(|k| k.len()).cloned()
}

pub fn overlaps(trace: &J, kernels: &[String]) -> BTreeMap<(String, String), f64> {
    let evs: Vec<&J> = match trace {
        J::Array(a) => a.iter().collect(),
        J::Object(_) => trace["traceEvents"].as_array().map(|a| a.iter().collect()).unwrap_or_default(),
        _ => vec![],
    };
    let mut iv: Vec<(String, u64, f64, f64)> = vec![];
    for e in evs {
        if e["ph"] != "X" || e["cat"] != "kernel" {
            continue;
        }
        let Some(k) = trace_kernel(e["name"].as_str().unwrap_or(""), kernels) else { continue };
        let s = e["ts"].as_f64().unwrap_or(0.0);
        let d = e["dur"].as_f64().unwrap_or(0.0);
        let stream = e["args"]["stream"].as_u64().or_else(|| e["tid"].as_u64()).unwrap_or(0);
        iv.push((k, stream, s, s + d));
    }
    iv.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
    let mut out: BTreeMap<(String, String), f64> = BTreeMap::new();
    for i in 0..iv.len() {
        for j in i + 1..iv.len() {
            if iv[j].2 >= iv[i].3 {
                break;
            }
            if iv[i].1 == iv[j].1 || iv[i].0 == iv[j].0 {
                continue;
            }
            let ov = iv[i].3.min(iv[j].3) - iv[j].2;
            if ov > 0.0 {
                let key = if iv[i].0 < iv[j].0 { (iv[i].0.clone(), iv[j].0.clone()) } else { (iv[j].0.clone(), iv[i].0.clone()) };
                *out.entry(key).or_default() += ov;
            }
        }
    }
    out
}

pub fn co_resident_pairs(sol: &J, c: &Contract) -> Vec<(String, String)> {
    let stream: BTreeMap<&str, &str> = c.kernels.iter().map(|k| (k.name.as_str(), k.stream.as_str())).collect();
    let mut v = vec![];
    for k in sol["kernels"].as_array().into_iter().flatten() {
        let a = k["kernel"].as_str().unwrap_or("");
        for (b, on) in k["co_resident"].as_object().into_iter().flatten() {
            if on != true || a == b || stream.get(a) == stream.get(b.as_str()) || stream.get(a).is_none() || stream.get(b.as_str()).is_none() {
                continue;
            }
            let key = if a < b.as_str() { (a.to_string(), b.clone()) } else { (b.clone(), a.to_string()) };
            if !v.contains(&key) {
                v.push(key);
            }
        }
    }
    v
}

pub fn run(env: &Env, a: &MemAuditArgs) -> Res<Outcome> {
    let c = Contract::load(&env.path(&a.contract))?;
    let contract_envs = c.dims.get(&a.env_dim).and_then(|d| c.eval(d).ok()).map(|v| v as u64);
    let target = a.envs.or(contract_envs);
    let tc = at_envs(&c, &a.env_dim, target);
    let (bad, arena) = alignment(&tc, &a.env_dim)?;
    let (bad_here, arena_here) = alignment(&c, &a.env_dim)?;
    let dev = a.device_mb.or_else(device_mb);
    let arena_mb = arena as f64 / 1048576.0;
    let peak_mb = arena_mb + CONTEXT_MB;
    let mut problems: Vec<String> = vec![];
    let fits = dev.map(|d| peak_mb <= d * VRAM_FRACTION);
    if fits == Some(false) {
        problems.push(format!("peak VRAM {:.0} MB (arena {:.0} MB + {CONTEXT_MB:.0} MB context) at {} envs exceeds {:.0}% of {:.0} MB", peak_mb, arena_mb, target.unwrap_or(0), VRAM_FRACTION * 100.0, dev.unwrap_or(0.0)));
    }
    for b in &bad {
        problems.push(format!("{} {} {} bytes is not a multiple of {ALIGN} (rem {}) at {} envs", b["buffer"].as_str().unwrap_or(""), b["what"].as_str().unwrap_or(""), b["bytes"], b["rem"], target.unwrap_or(0)));
    }
    let sol: J = std::fs::read_to_string(env.path(&a.sol)).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(J::Null);
    let names: Vec<String> = c.kernels.iter().map(|k| k.name.clone()).collect();
    let tp = env.path(&a.trace);
    let expected = co_resident_pairs(&sol, &c);
    let overlap = if tp.exists() {
        let tr: J = std::fs::read(&tp).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(J::Null);
        let ov = overlaps(&tr, &names);
        let missed: Vec<String> = expected.iter().filter(|p| ov.get(*p).copied().unwrap_or(0.0) <= 0.0).map(|(x, y)| format!("{x}+{y}")).collect();
        let measured: Vec<J> = ov.iter().map(|((x, y), us)| json!({"a": x, "b": y, "overlap_us": us, "co_resident": expected.contains(&(x.clone(), y.clone()))})).collect();
        for m in &missed {
            problems.push(format!("sol predicts {m} co-resident on different streams, but the end trace shows no overlap"));
        }
        json!({"measured": true, "trace": a.trace, "pairs": measured, "expected_co_resident": expected.iter().map(|(x, y)| format!("{x}+{y}")).collect::<Vec<_>>(), "missed": missed})
    } else {
        json!({"measured": false, "reason": format!("no {} (end measurement not run)", a.trace.display()), "expected_co_resident": expected.iter().map(|(x, y)| format!("{x}+{y}")).collect::<Vec<_>>()})
    };
    let data = json!({
        "target_envs": target, "contract_envs": contract_envs, "env_dim": a.env_dim,
        "arena_bytes": arena, "arena_bytes_contract_envs": arena_here, "context_mb_estimate": CONTEXT_MB, "peak_mb": peak_mb,
        "device_mb": dev, "fits": fits,
        "misaligned": bad, "misaligned_at_contract_envs": bad_here,
        "overlap": overlap, "problems": problems,
    });
    let out = env.path(&a.out);
    if let Some(d) = out.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    std::fs::write(&out, serde_json::to_string_pretty(&data).unwrap_or_default()).map_err(|e| e.to_string())?;
    let pass = problems.is_empty();
    let mut t = vec![format!(
        "native mem-audit: {}  {} envs: peak {:.1} MB (arena {:.1} MB) of {} device  misaligned {}  overlap {}",
        if pass { "PASS" } else { "FAIL" },
        target.unwrap_or(0),
        peak_mb,
        arena_mb,
        dev.map(|d| format!("{d:.0} MB")).unwrap_or_else(|| "unknown".into()),
        bad.len(),
        if overlap["measured"] == true { "measured" } else { "not measured" }
    )];
    for p in &problems {
        t.push(format!("  FAIL {p}"));
    }
    if !bad_here.is_empty() && target != contract_envs {
        t.push(format!("  note: {} misaligned at the contract's {} envs (verification size)", bad_here.len(), contract_envs.unwrap_or(0)));
    }
    t.push(format!("  details: {}", a.out.display()));
    Ok(Outcome::new(if pass { "pass" } else { "fail" }, data, t.join("\n")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Contract {
        Contract::parse(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/cartpole_ppo/contract.yaml")).unwrap()).unwrap()
    }

    #[test]
    fn misaligned_soa_stride_at_target_env_count() {
        let c = fixture();
        let (bad, _) = alignment(&at_envs(&c, "n_env", Some(1000)), "n_env").unwrap();
        assert!(bad.iter().any(|b| b["buffer"] == "state" && b["what"] == "soa_stride" && b["bytes"] == 4000 && b["rem"] == 32), "{bad:?}");
        let (good, _) = alignment(&at_envs(&c, "n_env", Some(1024)), "n_env").unwrap();
        assert!(good.iter().all(|b| b["buffer"] != "state"), "{good:?}");
    }

    #[test]
    fn peak_scales_with_env_count() {
        let c = fixture();
        let (_, small) = alignment(&at_envs(&c, "n_env", Some(1024)), "n_env").unwrap();
        let (_, big) = alignment(&at_envs(&c, "n_env", Some(1 << 20)), "n_env").unwrap();
        assert!(big > small * 500, "{small} {big}");
    }

    #[test]
    fn audit_fails_when_peak_exceeds_device() {
        let d = std::env::temp_dir().join(format!("tfa_memaudit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("native")).unwrap();
        std::fs::copy(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/cartpole_ppo/contract.yaml"), d.join("native/contract.yaml")).unwrap();
        let env = Env { project: d.clone(), root: None, json: true };
        let mut a = MemAuditArgs { contract: paths::CONTRACT.into(), envs: Some(1024), env_dim: "n_env".into(), device_mb: Some(16303.0), sol: paths::SOL.into(), trace: ".tfa/final/prof/trace.json".into(), out: ".tfa/mem_audit.json".into() };
        let r = run(&env, &a).unwrap();
        assert_eq!(r.verdict, "pass", "{}", r.text);
        a.envs = Some(1 << 22);
        let r = run(&env, &a).unwrap();
        assert_eq!(r.verdict, "fail");
        assert!(r.text.contains("exceeds"), "{}", r.text);
    }

    #[test]
    fn missed_overlap_vs_co_resident() {
        let c = fixture();
        let a = c.kernels.iter().find(|k| k.stream == "main").unwrap().name.clone();
        let b = c.kernels.iter().find(|k| k.stream != "main").unwrap().name.clone();
        let sol = json!({"kernels": [{"kernel": a, "co_resident": {b.clone(): true}}]});
        let exp = co_resident_pairs(&sol, &c);
        assert_eq!(exp.len(), 1);
        let names: Vec<String> = c.kernels.iter().map(|k| k.name.clone()).collect();
        let serial = json!({"traceEvents": [
            {"ph": "X", "cat": "kernel", "name": format!("{a}_kernel(float*)"), "ts": 0.0, "dur": 10.0, "args": {"stream": 7}},
            {"ph": "X", "cat": "kernel", "name": format!("{b}_kernel(float*)"), "ts": 10.0, "dur": 10.0, "args": {"stream": 9}}
        ]});
        assert!(overlaps(&serial, &names).is_empty());
        let par = json!([
            {"ph": "X", "cat": "kernel", "name": format!("{a}_kernel(float*)"), "ts": 0.0, "dur": 10.0, "args": {"stream": 7}},
            {"ph": "X", "cat": "kernel", "name": format!("{b}_kernel(float*)"), "ts": 4.0, "dur": 10.0, "args": {"stream": 9}}
        ]);
        let ov = overlaps(&par, &names);
        assert!((ov[&exp[0]] - 6.0).abs() < 1e-9, "{ov:?}");
    }
}
