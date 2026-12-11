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
    /// Attach `Sol` to measured kernels whose (demangled) name contains the contract kernel name.
    pub fn apply(&self, kernels: &mut [KernelStat], peak_bw_gbs: f64, peak_tflops: f64) -> Vec<String> {
        let mut notes = vec![];
        for ck in &self.kernels {
            let (bytes, flops) = match self.expected(ck) { Ok(x) => x, Err(e) => { notes.push(format!("{}: {e}", ck.name)); continue; } };
            let mut hit = false;
            for k in kernels.iter_mut().filter(|k| k.name.contains(&ck.name) && k.calls > 0 && k.total_ns > 0) {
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
