//! Contract-aware speed-of-light: expected bytes/FLOPs per kernel from native/contract.yaml
//! (plan Task 6 format) divided by measured time -> % of peak, without counter replay.
//! Kernel fields used: name, reads, writes, optional `flops` (number or expression over dims)
//! and optional `bytes` override. Buffer fields used: name, shape ([sym|int]), dtype.
use fta_prof_model::{KernelStat, Sol};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub struct Contract {
    pub buffers: Vec<Buffer>,
    pub kernels: Vec<Kernel>,
    pub dims: BTreeMap<String, serde_yaml::Value>,
}
#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub struct Buffer {
    pub name: String,
    pub shape: Vec<serde_yaml::Value>,
    pub dtype: String,
}
#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub struct Kernel {
    pub name: String,
    pub reads: Vec<String>,
    pub writes: Vec<String>,
    pub flops: Option<serde_yaml::Value>,
    pub bytes: Option<serde_yaml::Value>,
    /// owning module and slot kind (end-measurement attribution)
    pub module: String,
    pub slot: String,
    /// declared bound: memory | compute | latency
    pub bound: Option<String>,
}

/// `needle` occurs in `hay` as a whole identifier (not `sim_step` inside `sim_step_x`).
fn ident_in(hay: &str, needle: &str) -> bool {
    if needle.is_empty() { return false; }
    let id = |c: char| c.is_alphanumeric() || c == '_';
    hay.match_indices(needle).any(|(i, _)| !hay[..i].chars().next_back().is_some_and(id) && !hay[i + needle.len()..].chars().next().is_some_and(id))
}

fn idents(hay: &str) -> impl Iterator<Item = &str> {
    hay.split(|c: char| !(c.is_alphanumeric() || c == '_')).filter(|t| !t.is_empty())
}

pub fn dtype_bytes(d: &str) -> f64 {
    match d.to_ascii_lowercase().as_str() {
        "f64" | "float64" | "i64" | "int64" | "u64" => 8.0,
        "f32" | "float32" | "i32" | "int32" | "u32" => 4.0,
        "f16" | "bf16" | "float16" | "bfloat16" | "i16" | "u16" => 2.0,
        "u8" | "i8" | "bool" | "fp8" | "e4m3" | "e5m2" => 1.0,
        _ => 4.0,
    }
}

impl Contract {
    pub fn load(path: &std::path::Path) -> Result<Contract, String> {
        let t = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_yaml::from_str(&t).map_err(|e| format!("{}: {e}", path.display()))
    }
    fn dim(&self, v: &serde_yaml::Value) -> Result<f64, String> {
        match v {
            serde_yaml::Value::Number(n) => n.as_f64().ok_or("bad number".into()),
            serde_yaml::Value::String(s) => self.eval(s),
            _ => Err(format!("bad dim {v:?}")),
        }
    }
    /// Evaluate `a*b+c` style expressions over dims (+ - * / and parentheses).
    pub fn eval(&self, e: &str) -> Result<f64, String> {
        let toks: Vec<String> = {
            let mut v = vec![]; let mut cur = String::new();
            for ch in e.chars() {
                if "+-*/()".contains(ch) { if !cur.trim().is_empty() { v.push(cur.trim().to_string()); } cur.clear(); v.push(ch.to_string()); }
                else if !ch.is_whitespace() { cur.push(ch); }
            }
            if !cur.is_empty() { v.push(cur); }
            v
        };
        let mut i = 0;
        let r = self.expr(&toks, &mut i)?;
        if i != toks.len() { return Err(format!("trailing tokens in `{e}`")); }
        Ok(r)
    }
    fn expr(&self, t: &[String], i: &mut usize) -> Result<f64, String> {
        let mut v = self.term(t, i)?;
        while *i < t.len() && (t[*i] == "+" || t[*i] == "-") { let op = t[*i].clone(); *i += 1; let r = self.term(t, i)?; if op == "+" { v += r } else { v -= r } }
        Ok(v)
    }
    fn term(&self, t: &[String], i: &mut usize) -> Result<f64, String> {
        let mut v = self.atom(t, i)?;
        while *i < t.len() && (t[*i] == "*" || t[*i] == "/") { let op = t[*i].clone(); *i += 1; let r = self.atom(t, i)?; if op == "*" { v *= r } else { v /= r } }
        Ok(v)
    }
    fn atom(&self, t: &[String], i: &mut usize) -> Result<f64, String> {
        let tok = t.get(*i).ok_or("unexpected end")?.clone();
        *i += 1;
        if tok == "(" { let v = self.expr(t, i)?; *i += 1; return Ok(v); }
        if let Ok(x) = tok.parse::<f64>() { return Ok(x); }
        let d = self.dims.get(&tok).ok_or(format!("unknown dim `{tok}`"))?;
        self.dim(d)
    }
    pub fn buffer_bytes(&self, name: &str) -> Result<f64, String> {
        let b = self.buffers.iter().find(|b| b.name == name).ok_or(format!("unknown buffer `{name}`"))?;
        let mut n = 1.0;
        for s in &b.shape { n *= self.dim(s)?; }
        Ok(n * dtype_bytes(&b.dtype))
    }
    /// (bytes, flops) per launch for a contract kernel.
    pub fn expected(&self, k: &Kernel) -> Result<(f64, f64), String> {
        let bytes = match &k.bytes { Some(b) => self.dim(b)?, None => k.reads.iter().chain(&k.writes).map(|b| self.buffer_bytes(b)).sum::<Result<f64, _>>()? };
        let flops = match &k.flops { Some(f) => self.dim(f)?, None => 0.0 };
        Ok((bytes, flops))
    }
    /// The contract kernel a measured kernel name (or a finding's `where`) refers to: the longest contract
    /// name found in it as a whole identifier.
    pub fn kernel_for(&self, name: &str) -> Option<&Kernel> {
        let best = |f: &dyn Fn(&Kernel) -> bool| self.kernels.iter().filter(|k| !k.name.is_empty() && f(k)).max_by_key(|k| k.name.len());
        // mangled names (`_Z10policy_fwdPf`): the identifier follows its length
        best(&|k| ident_in(name, &k.name))
            .or_else(|| best(&|k| name.contains(&format!("{}{}", k.name.len(), k.name))))
            // launcher naming: `<name>_kernel`, `k_<name>`, and sub-kernels of one contract launch
            // (`policy_bwd_dz_kernel` belongs to `policy_bwd`)
            .or_else(|| best(&|k| idents(name).any(|id| {
                let id = id.strip_prefix("k_").unwrap_or(id);
                let (id, decorated) = match id.strip_suffix("_kernel").or_else(|| id.strip_suffix("Kernel")).or_else(|| id.strip_suffix("_k")) { Some(x) => (x, true), None => (id, false) };
                id == k.name || decorated && id.strip_prefix(k.name.as_str()).is_some_and(|r| r.starts_with('_'))
            })))
    }
    /// Append `module=<m> slot=<s>` to the evidence of every finding about a contract kernel.
    pub fn attribute(&self, findings: &mut [fta_prof_model::Finding]) {
        for f in findings.iter_mut() {
            let Some(k) = self.kernel_for(&f.where_) else { continue };
            if k.module.is_empty() || f.evidence.contains(" module=") { continue; }
            f.evidence = format!("{} module={} slot={} kernel={}", f.evidence, k.module, k.slot, k.name);
        }
    }
    /// One row per contract kernel (contract order), launched or not. `bound` is the measured bound when
    /// launched with a SOL, else the declared one; `time_pct` = share of all measured kernel time.
    pub fn sol_table(&self, kernels: &[KernelStat]) -> Vec<serde_json::Value> {
        let total: f64 = kernels.iter().map(|k| k.total_ns as f64).sum::<f64>().max(1.0);
        let r1 = |x: f64| (x * 10.0).round() / 10.0;
        self.kernels.iter().map(|ck| {
            let ms: Vec<&KernelStat> = kernels.iter().filter(|k| k.calls > 0 && self.kernel_for(&k.name).is_some_and(|c| std::ptr::eq(c, ck))).collect();
            let t: f64 = ms.iter().map(|k| k.total_ns as f64).sum();
            let w = |f: fn(&Sol) -> f64| { let tw: f64 = ms.iter().filter(|k| k.sol.is_some()).map(|k| k.total_ns as f64).sum(); if tw > 0.0 { ms.iter().filter_map(|k| k.sol.as_ref().map(|s| f(s) * k.total_ns as f64)).sum::<f64>() / tw } else { 0.0 } };
            let measured = ms.iter().filter_map(|k| k.sol.as_ref()).max_by_key(|s| (s.achieved_bw_pct.max(s.achieved_flops_pct) * 10.0) as i64).map(|s| s.bound.clone());
            serde_json::json!({"kernel": ck.name, "module": ck.module, "slot": ck.slot,
                "bound": measured.or_else(|| ck.bound.clone()).unwrap_or_default(), "bound_expected": ck.bound,
                "bw_pct": r1(w(|s| s.achieved_bw_pct)), "flops_pct": r1(w(|s| s.achieved_flops_pct)), "time_pct": r1(100.0 * t / total),
                "launched": !ms.is_empty(), "calls": ms.iter().map(|k| k.calls).sum::<u64>()})
        }).collect()
    }
    /// Attach `Sol` to measured kernels that refer to the contract kernel (see `kernel_for`).
    pub fn apply(&self, kernels: &mut [KernelStat], peak_bw_gbs: f64, peak_tflops: f64) -> Vec<String> {
        let mut notes = vec![];
        for ck in &self.kernels {
            let (bytes, flops) = match self.expected(ck) { Ok(x) => x, Err(e) => { notes.push(format!("{}: {e}", ck.name)); continue; } };
            let mut hit = false;
            for k in kernels.iter_mut().filter(|k| self.kernel_for(&k.name).is_some_and(|c| std::ptr::eq(c, ck)) && k.calls > 0 && k.total_ns > 0) {
                hit = true;
                let t = k.total_ns as f64 / k.calls as f64 * 1e-9;
                let bw = bytes / t / (peak_bw_gbs * 1e9) * 100.0;
                let fl = flops / t / (peak_tflops * 1e12) * 100.0;
                // roofline: which ceiling is closer to being the limit
                let bound = if bw.max(fl) < 40.0 { "latency" } else if bw >= fl { "memory" } else { "compute" };
                k.sol = Some(Sol { bytes, flops, achieved_bw_pct: (bw * 10.0).round() / 10.0, achieved_flops_pct: (fl * 10.0).round() / 10.0, bound: bound.into() });
            }
            if !hit { notes.push(format!("{}: no measured kernel matched", ck.name)); }
        }
        notes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn launcher_suffixes_match() {
        let c: Contract = serde_yaml::from_str("dims: {}\nbuffers: []\nkernels:\n  - {name: policy_bwd, module: policy}\n  - {name: sim_step, module: sim}\n").unwrap();
        assert_eq!(c.kernel_for("sim_step_kernel(const float *, int)").map(|k| k.name.as_str()), Some("sim_step"));
        assert_eq!(c.kernel_for("policy_bwd_dz_kernel(const float *)").map(|k| k.name.as_str()), Some("policy_bwd"));
        assert_eq!(c.kernel_for("k_sim_step").map(|k| k.name.as_str()), Some("sim_step"));
        assert!(c.kernel_for("k_step_advance(FtaStepCtl *)").is_none());
    }
    #[test]
    fn sol_from_contract() {
        let c: Contract = serde_yaml::from_str(r#"
dims: {n_env: 4096, obs: 64}
buffers:
  - {name: obs, shape: [n_env, obs], dtype: f32}
  - {name: act, shape: [n_env, 4], dtype: bf16}
kernels:
  - {name: policy_fwd, reads: [obs], writes: [act], flops: "2*n_env*obs*4"}
"#).unwrap();
        let (b, f) = c.expected(&c.kernels[0]).unwrap();
        assert_eq!(b, 4096.0 * 64.0 * 4.0 + 4096.0 * 4.0 * 2.0);
        assert_eq!(f, 2.0 * 4096.0 * 64.0 * 4.0);
        let mut ks = vec![KernelStat { name: "void policy_fwd<float>(...)".into(), calls: 10, total_ns: 10_000, ..Default::default() }];
        let notes = c.apply(&mut ks, 1000.0, 10.0);
        assert!(notes.is_empty());
        let s = ks[0].sol.as_ref().unwrap();
        // 1080 KB in 1 us = 1.08 TB/s of 1 TB/s peak
        assert!((s.achieved_bw_pct - 108.1).abs() < 0.2, "{}", s.achieved_bw_pct);
        assert_eq!(s.bound, "memory");
    }
}
