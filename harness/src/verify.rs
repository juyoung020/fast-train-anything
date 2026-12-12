//! `tfa verify` — Task F1: the adversarial gate. Interface: skills/training-fast-anything/interfaces.md.
//!
//! This process is the only one that reads truth. It stages inputs only (`verify_in/`), lets the
//! native binary (a separate process, `--fta-verify`) write `verify_out/`, and compares.
//!
//! Defences against a fast-but-wrong kernel:
//! - outputs are prefilled with sentinels by the binary; a sentinel left (NaN where truth is finite,
//!   or 0xA5 bytes) is reported as "output never written" — skipped compute cannot pass;
//! - every L1 case also runs as `<case>~env<e>`: env `e`'s inputs are replaced by another env's
//!   inputs; every other env must still match its own truth (cross-batch leakage) and env `e` must
//!   follow its new inputs (cached output) unless the case injects RNG;
//! - every L1 case also runs as `<case>~h<s>` on each held-out seed (`heldout/`, never staged into a
//!   worker's view with expected values) — memorised / seed-overfit outputs fail there;
//! - the problem size is the spec's (`problem_size` must equal the contract dims);
//! - tolerance per element: `|native − ref_hi| ≤ k·|ref_lowp − ref_hi| + 4 ULP(dtype, |ref_hi|)`,
//!   `k = 2`; integer / bool buffers match exactly; only without any low-precision record the fixed
//!   table in `numerics.rs` applies;
//! - `native/status.json` is written only here and only by an authoritative run (full case set, no
//!   flags off, no replay). `--fast` / `--case` runs may only clear `pass`, never set it. A status file
//!   changed by anyone else since the last write (sha in `.tfa/status.sha256`) is reset to all-fail.
//!
//! L2 (`l2/seed<s>`): the binary runs `iters` training iterations from seed `s` with injected RNG and
//! writes the env-step functions' outputs (truth names) to `verify_out/l2/seed<s>.safetensors`.
//! Calls `< horizon.h` are compared element-wise like L1, later calls pooled per tensor and compared as
//! distributions (two-sample KS, p ≥ 0.01). L3 (`l3`): the binary writes the spec invariants
//! (`ep_return`, `ep_len`, `inv/*`) to `verify_out/l3.safetensors`; each is KS-compared with
//! `truth/l3.safetensors`.
//!
//! Oracle mixing (`--replay m,..`): for a case of a replayed module the expected outputs of that
//! case are staged as `verify_in/replay/<case>.safetensors` (keys = output buffer keys); L2/L3 get the
//! truth files under `verify_in/replay/`. Replay and flags-off runs never touch status.
use crate::contract_types::{Contract, DType, Dim, L1Case};
use crate::native_cli::{paths, Env, VerifyArgs};
use crate::result_types::{self as rt, LayerResult, Mismatch, StagedCase, StagedCases, VerifyDone, VerifyReport};
use crate::spec_types::Spec;
use crate::status_types::{CaseStatus, ModuleStatus, Status, WRITER};
use crate::unit::Outcome;
use crate::util::{now, sha256, Res};
use serde_json::{json, Value as J};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

/// tolerance multiplier on the reference's own low-precision error
pub const K: f64 = 2.0;
/// ULPs added to every float limit
pub const ATOL_ULP: f64 = 4.0;
/// KS acceptance level (L2 after the horizon, L3)
pub const KS_P: f64 = 0.01;

// =====================================================================================
// safetensors (minimal reader / writer; no extra dependency)
// =====================================================================================
pub mod st {
    use super::*;

    #[derive(Debug, Clone, PartialEq)]
    pub struct T {
        pub dtype: DType,
        pub shape: Vec<usize>,
        pub data: Vec<u8>,
    }

    pub type Tensors = BTreeMap<String, T>;

    fn code(d: DType) -> &'static str {
        match d {
            DType::F64 => "F64",
            DType::F32 => "F32",
            DType::F16 => "F16",
            DType::Bf16 => "BF16",
            DType::I64 => "I64",
            DType::I32 => "I32",
            DType::I16 => "I16",
            DType::I8 => "I8",
            DType::U64 => "U64",
            DType::U32 => "U32",
            DType::U16 => "U16",
            DType::U8 => "U8",
            DType::Bool => "BOOL",
        }
    }
    fn parse_code(s: &str) -> Option<DType> {
        Some(match s {
            "F64" => DType::F64,
            "F32" => DType::F32,
            "F16" => DType::F16,
            "BF16" => DType::Bf16,
            "I64" => DType::I64,
            "I32" => DType::I32,
            "I16" => DType::I16,
            "I8" => DType::I8,
            "U64" => DType::U64,
            "U32" => DType::U32,
            "U16" => DType::U16,
            "U8" => DType::U8,
            "BOOL" => DType::Bool,
            _ => return None,
        })
    }

    impl T {
        pub fn numel(&self) -> usize {
            self.shape.iter().product()
        }
        pub fn get(&self, i: usize) -> f64 {
            let w = self.dtype.bytes();
            let b = &self.data[i * w..(i + 1) * w];
            match self.dtype {
                DType::F64 => f64::from_le_bytes(b.try_into().unwrap()),
                DType::F32 => f32::from_le_bytes(b.try_into().unwrap()) as f64,
                DType::F16 => crate::numerics::f16_to_f32(u16::from_le_bytes(b.try_into().unwrap())) as f64,
                DType::Bf16 => crate::numerics::bf16_to_f32(u16::from_le_bytes(b.try_into().unwrap())) as f64,
                DType::I64 => i64::from_le_bytes(b.try_into().unwrap()) as f64,
                DType::I32 => i32::from_le_bytes(b.try_into().unwrap()) as f64,
                DType::I16 => i16::from_le_bytes(b.try_into().unwrap()) as f64,
                DType::I8 => b[0] as i8 as f64,
                DType::U64 => u64::from_le_bytes(b.try_into().unwrap()) as f64,
                DType::U32 => u32::from_le_bytes(b.try_into().unwrap()) as f64,
                DType::U16 => u16::from_le_bytes(b.try_into().unwrap()) as f64,
                DType::U8 | DType::Bool => b[0] as f64,
            }
        }
        pub fn to_f64(&self) -> Vec<f64> {
            (0..self.numel()).map(|i| self.get(i)).collect()
        }
        pub fn from_f64(dtype: DType, shape: Vec<usize>, v: &[f64]) -> T {
            let mut data = Vec::with_capacity(v.len() * dtype.bytes());
            for &x in v {
                match dtype {
                    DType::F64 => data.extend(x.to_le_bytes()),
                    DType::F32 => data.extend((x as f32).to_le_bytes()),
                    DType::F16 => data.extend(crate::numerics::f32_to_f16(x as f32).to_le_bytes()),
                    DType::Bf16 => data.extend(crate::numerics::f32_to_bf16(x as f32).to_le_bytes()),
                    DType::I64 => data.extend((x as i64).to_le_bytes()),
                    DType::I32 => data.extend((x as i32).to_le_bytes()),
                    DType::I16 => data.extend((x as i16).to_le_bytes()),
                    DType::I8 => data.push(x as i8 as u8),
                    DType::U64 => data.extend((x as u64).to_le_bytes()),
                    DType::U32 => data.extend((x as u32).to_le_bytes()),
                    DType::U16 => data.extend((x as u16).to_le_bytes()),
                    DType::U8 | DType::Bool => data.push(x as u8),
                }
            }
            T { dtype, shape, data }
        }
        /// element `i` is the sentinel byte pattern (0xA5 in every byte)
        pub fn a5(&self, i: usize) -> bool {
            let w = self.dtype.bytes();
            self.data[i * w..(i + 1) * w].iter().all(|&b| b == 0xA5)
        }
        /// row `i` of the first dimension
        pub fn row(&self, i: usize) -> Res<T> {
            if self.shape.is_empty() || i >= self.shape[0] {
                return Err(format!("row {i} out of range for shape {:?}", self.shape));
            }
            let rest: usize = self.shape[1..].iter().product();
            let w = self.dtype.bytes();
            Ok(T { dtype: self.dtype, shape: self.shape[1..].to_vec(), data: self.data[i * rest * w..(i + 1) * rest * w].to_vec() })
        }
        /// copy every element whose index along `axis` is `src` onto index `dst`
        pub fn copy_slice(&mut self, axis: usize, src: usize, dst: usize) {
            let w = self.dtype.bytes();
            let inner: usize = self.shape[axis + 1..].iter().product::<usize>() * w;
            let outer: usize = self.shape[..axis].iter().product();
            let n = self.shape[axis];
            for o in 0..outer {
                let s = (o * n + src) * inner;
                let d = (o * n + dst) * inner;
                let tmp = self.data[s..s + inner].to_vec();
                self.data[d..d + inner].copy_from_slice(&tmp);
            }
        }
        /// index along `axis` of flat element `i`
        pub fn axis_index(&self, axis: usize, i: usize) -> usize {
            let inner: usize = self.shape[axis + 1..].iter().product();
            (i / inner.max(1)) % self.shape[axis].max(1)
        }
        pub fn unravel(&self, mut i: usize) -> Vec<u64> {
            let mut idx = vec![0u64; self.shape.len()];
            for a in (0..self.shape.len()).rev() {
                let n = self.shape[a].max(1);
                idx[a] = (i % n) as u64;
                i /= n;
            }
            idx
        }
    }

    pub fn read(p: &Path) -> Res<Tensors> {
        let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
        parse(&b).map_err(|e| format!("{}: {e}", p.display()))
    }
    pub fn parse(b: &[u8]) -> Res<Tensors> {
        if b.len() < 8 {
            return Err("not a safetensors file (too short)".into());
        }
        let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
        if 8 + n > b.len() {
            return Err("safetensors header longer than the file".into());
        }
        let h: J = serde_json::from_slice(&b[8..8 + n]).map_err(|e| format!("safetensors header: {e}"))?;
        let body = &b[8 + n..];
        let mut out = Tensors::new();
        for (k, v) in h.as_object().ok_or("safetensors header is not an object")? {
            if k == "__metadata__" {
                continue;
            }
            let dt = v["dtype"].as_str().and_then(parse_code).ok_or(format!("{k}: unknown dtype {}", v["dtype"]))?;
            let shape: Vec<usize> = v["shape"].as_array().ok_or(format!("{k}: no shape"))?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
            let off = v["data_offsets"].as_array().ok_or(format!("{k}: no data_offsets"))?;
            let (s, e) = (off[0].as_u64().unwrap_or(0) as usize, off[1].as_u64().unwrap_or(0) as usize);
            if e > body.len() || s > e || e - s != shape.iter().product::<usize>() * dt.bytes() {
                return Err(format!("{k}: bad data_offsets"));
            }
            out.insert(k.clone(), T { dtype: dt, shape, data: body[s..e].to_vec() });
        }
        Ok(out)
    }
    pub fn write(p: &Path, ts: &Tensors) -> Res {
        let mut h = serde_json::Map::new();
        let mut off = 0usize;
        for (k, t) in ts {
            h.insert(k.clone(), json!({"dtype": code(t.dtype), "shape": t.shape, "data_offsets": [off, off + t.data.len()]}));
            off += t.data.len();
        }
        let mut hs = serde_json::to_vec(&J::Object(h)).map_err(|e| e.to_string())?;
        while hs.len() % 8 != 0 {
            hs.push(b' ');
        }
        let mut b = (hs.len() as u64).to_le_bytes().to_vec();
        b.extend(hs);
        for t in ts.values() {
            b.extend(&t.data);
        }
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        std::fs::write(p, b).map_err(|e| format!("{}: {e}", p.display()))
    }
}
use st::{Tensors, T};

// =====================================================================================
// statistics
// =====================================================================================
/// Two-sample Kolmogorov–Smirnov: (D, asymptotic p-value).
pub fn ks_2samp(a: &[f64], b: &[f64]) -> (f64, f64) {
    if a.is_empty() || b.is_empty() {
        return (1.0, 0.0);
    }
    let mut x: Vec<f64> = a.iter().copied().filter(|v| !v.is_nan()).collect();
    let mut y: Vec<f64> = b.iter().copied().filter(|v| !v.is_nan()).collect();
    if x.len() != a.len() || y.len() != b.len() || x.is_empty() || y.is_empty() {
        return (1.0, 0.0);
    }
    x.sort_by(|p, q| p.partial_cmp(q).unwrap());
    y.sort_by(|p, q| p.partial_cmp(q).unwrap());
    let (n, m) = (x.len() as f64, y.len() as f64);
    let (mut i, mut j, mut d) = (0usize, 0usize, 0f64);
    while i < x.len() && j < y.len() {
        let v = x[i].min(y[j]);
        while i < x.len() && x[i] <= v {
            i += 1;
        }
        while j < y.len() && y[j] <= v {
            j += 1;
        }
        d = d.max((i as f64 / n - j as f64 / m).abs());
    }
    let en = (n * m / (n + m)).sqrt();
    let lam = (en + 0.12 + 0.11 / en) * d;
    let mut p = 0.0;
    for k in 1..=100 {
        let t = 2.0 * (if k % 2 == 1 { 1.0 } else { -1.0 }) * (-2.0 * (k * k) as f64 * lam * lam).exp();
        p += t;
        if t.abs() < 1e-12 {
            break;
        }
    }
    (d, p.clamp(0.0, 1.0))
}

/// Size of one unit in the last place of `|x|` in dtype `d` (0 for integer types).
pub fn ulp_of(x: f64, d: DType) -> f64 {
    let a = x.abs();
    if !a.is_finite() {
        return 0.0;
    }
    match d {
        DType::F64 => f64::from_bits(a.to_bits() + 1) - a,
        DType::F32 => {
            let f = (a as f32).min(f32::MAX);
            (f32::from_bits(f.to_bits() + 1) - f) as f64
        }
        DType::F16 | DType::Bf16 => {
            let (mant, emin) = if d == DType::F16 { (10, -14) } else { (7, -126) };
            let e = if a > 0.0 { a.log2().floor() as i32 } else { emin };
            2f64.powi(e.max(emin) - mant)
        }
        _ => 0.0,
    }
}

// =====================================================================================
// plan
// =====================================================================================
#[derive(Debug, Clone, PartialEq)]
enum Var {
    Visible,
    /// env `e` takes env `src`'s inputs
    Env { e: usize, src: usize },
    Held(u64),
}

#[derive(Debug, Clone)]
struct Planned {
    staged: StagedCase,
    base: String,
    var: Var,
}

struct Ctx {
    contract: Contract,
    spec: Option<Spec>,
    n_env: Option<usize>,
    truth_dir: PathBuf,
    lowp_dir: PathBuf,
    heldout_dir: PathBuf,
    rng_dir: PathBuf,
    visible_seed: u64,
    heldout_seeds: Vec<u64>,
    files: HashMap<PathBuf, Option<Tensors>>,
    /// truth elements the reference itself cannot reproduce (read before written; `truth/roots.json`
    /// `nondeterministic`), keyed `<fn>/<var>`: masked NaN in every truth file, never compared, staged as 0
    masks: HashMap<String, BTreeSet<usize>>,
}

/// `truth/roots.json`: `{"<fn>/<var>": {"names": [..], "nondeterministic": [..]}}` -> element indices to skip.
fn load_masks(truth_dir: &Path) -> HashMap<String, BTreeSet<usize>> {
    let mut m = HashMap::new();
    let Ok(j) = crate::util::read_json(&truth_dir.join("roots.json")) else { return m };
    for (k, v) in j.as_object().into_iter().flatten() {
        let names: Vec<&str> = v["names"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect()).unwrap_or_default();
        let bad: BTreeSet<usize> = v["nondeterministic"].as_array().into_iter().flatten().filter_map(|x| x.as_str()).filter_map(|b| names.iter().position(|n| *n == b)).collect();
        if !bad.is_empty() {
            m.insert(k.clone(), bad);
        }
    }
    m
}

fn seeds_in(dir: &Path) -> Vec<u64> {
    let mut v: Vec<u64> = std::fs::read_dir(dir)
        .map(|r| {
            r.flatten()
                .filter_map(|e| {
                    let n = e.file_name().to_string_lossy().to_string();
                    n.strip_prefix("seed")?.strip_suffix(".safetensors")?.parse().ok()
                })
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

fn split_key(k: &str) -> (String, Option<usize>) {
    if let Some(p) = k.find('[') {
        if k.ends_with(']') {
            if let Ok(i) = k[p + 1..k.len() - 1].trim().parse() {
                return (k[..p].to_string(), Some(i));
            }
        }
    }
    (k.to_string(), None)
}

fn h64(s: &str) -> u64 {
    let d = sha256(s.as_bytes());
    u64::from_str_radix(&d[..16], 16).unwrap_or(0)
}

impl Ctx {
    fn file(&mut self, p: &Path) -> Option<&Tensors> {
        if !self.files.contains_key(p) {
            let v = if p.exists() { st::read(p).ok() } else { None };
            self.files.insert(p.to_path_buf(), v);
        }
        self.files.get(p).and_then(|o| o.as_ref())
    }
    fn hi_path(&self, seed: u64, held: bool) -> PathBuf {
        if held { self.heldout_dir.join(format!("seed{seed}.safetensors")) } else { self.truth_dir.join(format!("seed{seed}.safetensors")) }
    }
    fn lo_path(&self, seed: u64) -> PathBuf {
        self.lowp_dir.join(format!("seed{seed}.safetensors"))
    }
    fn tensor(&mut self, p: &Path, name: &str) -> Option<T> {
        self.file(p).and_then(|f| f.get(name).cloned())
    }
    /// masked element indices of truth tensor `<fn>/in|out/<var>@<call>`
    fn mask(&self, tn: &str) -> Option<&BTreeSet<usize>> {
        let b = tn.split('@').next().unwrap_or(tn);
        let key = b.replacen("/in/", "/", 1).replacen("/out/", "/", 1);
        self.masks.get(&key)
    }
    /// a staged input: masked (unreproducible, NaN in truth) elements become 0 so they cannot poison the native
    fn unmask(&self, tn: &str, mut t: T) -> T {
        if let Some(m) = self.mask(tn) {
            if t.dtype.is_float() {
                let mut v = t.to_f64();
                for &i in m {
                    if i < v.len() && v[i].is_nan() {
                        v[i] = 0.0;
                    }
                }
                t = T::from_f64(t.dtype, t.shape.clone(), &v);
            }
        }
        t
    }
    /// axis of the env dimension of buffer key `k` (logical shape; a `[i]` key drops the first dim)
    fn env_axis(&self, k: &str) -> Option<usize> {
        let (b, row) = split_key(k);
        let buf = self.contract.buffer(&b)?;
        let shape: &[Dim] = if row.is_some() { buf.shape.get(1..)? } else { &buf.shape };
        shape.iter().position(|d| matches!(d, Dim::E(s) if s.trim() == "n_env"))
    }
    fn dtype(&self, k: &str) -> Option<DType> {
        self.contract.buffer(&split_key(k).0).map(|b| b.dtype)
    }
    fn case_uses_rng(&self, c: &L1Case) -> bool {
        !c.rng_calls.is_empty() || c.run.iter().any(|k| self.contract.kernel(k).map(|k| !k.rng.is_empty()).unwrap_or(false))
    }
    fn env_variant(&self, c: &L1Case) -> Option<Var> {
        let n = self.n_env?;
        if n < 2 || !c.expect.keys().any(|k| self.env_axis(k).is_some()) {
            return None;
        }
        let e = (h64(&format!("env:{}", c.name)) % n as u64) as usize;
        Some(Var::Env { e, src: (e + 1 + (h64(&format!("src:{}", c.name)) % (n as u64 - 1)) as usize) % n })
    }
}

fn var_suffix(v: &Var) -> String {
    match v {
        Var::Visible => String::new(),
        Var::Env { e, .. } => format!("~env{e}"),
        Var::Held(s) => format!("~h{s}"),
    }
}

/// Staged inputs carry the contract buffer's dtype (the reference may record f64 / i64 / bool where the
/// contract chose f32 / i32): the native binary uploads bytes as they are. A 0-d truth becomes `[1]`.
fn to_buffer_dtype(cx: &Ctx, k: &str, t: T) -> T {
    let Some(dt) = cx.dtype(k) else { return t };
    if t.dtype == dt && !t.shape.is_empty() {
        return t;
    }
    let shape = if t.shape.is_empty() { vec![1] } else { t.shape.clone() };
    T::from_f64(dt, shape, &t.to_f64())
}

/// logical shape of buffer key `k` (a `[i]` key drops the first dim)
fn logical_shape(cx: &Ctx, k: &str) -> Option<Vec<usize>> {
    let (b, row) = split_key(k);
    let buf = cx.contract.buffer(&b)?;
    let dims: &[Dim] = if row.is_some() { buf.shape.get(1..)? } else { &buf.shape };
    dims.iter().map(|d| cx.contract.eval(d).ok().map(|x| x as usize)).collect()
}

/// Truth recorded flat (e.g. `[n*4]`) for a buffer the contract shapes `[n_env, n]`: same elements,
/// row-major, so view the truth in the buffer's logical shape before env swaps and comparison.
fn to_logical_shape(cx: &Ctx, k: &str, mut t: T) -> T {
    if let Some(ls) = logical_shape(cx, k) {
        if !ls.is_empty() && ls != t.shape && ls.iter().product::<usize>() == t.numel() {
            t.shape = ls;
        }
    }
    t
}

/// Truth name for key `k` under variant `v`: a per-env row key `b[e]` (buffer whose first dim is
/// n_env, split into one key per env) takes env `src`'s truth (`b[src]`) when the case maps it.
fn var_tn<'a>(cx: &Ctx, v: &Var, k: &str, map: &'a BTreeMap<String, String>, tn: &'a str) -> &'a str {
    if let Var::Env { e, src } = v {
        let (b, row) = split_key(k);
        if row == Some(*e) {
            let first_is_env = cx.contract.buffer(&b).and_then(|bb| bb.shape.first().cloned()).map(|d| matches!(d, Dim::E(s) if s.trim() == "n_env")).unwrap_or(false);
            if first_is_env {
                if let Some(t) = map.get(&format!("{b}[{src}]")) {
                    return t.as_str();
                }
            }
        }
    }
    tn
}

/// Apply a variant's env swap to tensor `t` stored under buffer key `k`.
fn apply_var(cx: &Ctx, v: &Var, k: &str, t: T) -> T {
    let mut t = to_logical_shape(cx, k, t);
    if let Var::Env { e, src } = v {
        if let Some(ax) = cx.env_axis(k) {
            if ax < t.shape.len() && *e < t.shape[ax] && *src < t.shape[ax] {
                t.copy_slice(ax, *src, *e);
            }
        }
    }
    t
}

fn load_ctx(env: &Env, a: &VerifyArgs) -> Res<Ctx> {
    let cp = env.path(&a.contract);
    let contract = Contract::load(&cp).map_err(|e| format!("{e}\nhint: tfa native new writes native/contract.yaml (or pass --contract)"))?;
    let sp = env.path(&a.spec);
    let spec = if sp.exists() { Some(Spec::load(&sp)?) } else { None };
    let n_env = contract.dims.get("n_env").and_then(|d| contract.eval(d).ok()).map(|x| x as usize);
    let truth_dir = env.path(&a.truth);
    let heldout_dir = env.path(&a.heldout);
    let visible_seed = seeds_in(&truth_dir).first().copied().unwrap_or(0);
    let heldout_seeds = seeds_in(&heldout_dir).into_iter().filter(|s| *s != visible_seed).collect();
    let masks = load_masks(&truth_dir);
    Ok(Ctx { contract, spec, n_env, truth_dir, lowp_dir: env.path(&a.truth_lowp), heldout_dir, rng_dir: env.path(&a.rng), visible_seed, heldout_seeds, files: HashMap::new(), masks })
}

/// Problem size fixed by the spec: every `problem_size` entry that is a contract dim must match.
fn check_problem_size(cx: &Ctx) -> Vec<String> {
    let mut bad = vec![];
    if let Some(s) = &cx.spec {
        for (k, want) in &s.problem_size {
            if let Some(d) = cx.contract.dims.get(k) {
                match cx.contract.eval(d) {
                    Ok(v) if v as i64 == *want => {}
                    Ok(v) => bad.push(format!("{k}={v} (spec {want})")),
                    Err(e) => bad.push(format!("{k}: {e}")),
                }
            }
        }
    }
    bad
}

struct Sel {
    layers: Vec<String>,
    module: Option<String>,
    case: Option<String>,
    env_filter: Option<usize>,
    fast: bool,
}

fn sel_from(a: &VerifyArgs) -> Sel {
    let (case, env_filter) = match &a.case {
        Some(c) => match c.split_once('#') {
            Some((n, e)) => (Some(n.to_string()), e.parse().ok()),
            None => (Some(c.clone()), None),
        },
        None => (None, None),
    };
    Sel { layers: a.layers.iter().map(|l| l.trim().to_uppercase()).collect(), module: a.module.clone(), case, env_filter, fast: a.fast }
}

fn case_matches(sel: &Sel, base: &str, full: &str) -> bool {
    match &sel.case {
        None => true,
        Some(c) => c == base || c == full,
    }
}

fn plan(cx: &mut Ctx, sel: &Sel) -> Res<Vec<Planned>> {
    let mut out = vec![];
    if sel.layers.iter().any(|l| l == "L1") {
        let mut cases: Vec<L1Case> = cx.contract.l1_cases.iter().filter(|c| sel.module.as_ref().map(|m| &c.module == m).unwrap_or(true)).cloned().collect();
        if sel.fast {
            // deterministic per-agent sample: half of each module's cases (at least one)
            let agent = std::env::var("FTA_MODULE").unwrap_or_default();
            let mut by: BTreeMap<String, Vec<L1Case>> = BTreeMap::new();
            for c in cases {
                by.entry(c.module.clone()).or_default().push(c);
            }
            cases = vec![];
            for (_, mut v) in by {
                v.sort_by_key(|c| h64(&format!("{agent}/{}", c.name)));
                let n = v.len().div_ceil(2).max(1);
                cases.extend(v.into_iter().take(n));
            }
        }
        for c in cases {
            let mut vars = vec![Var::Visible];
            if let Some(v) = cx.env_variant(&c) {
                vars.push(v);
            }
            if !sel.fast {
                vars.extend(cx.heldout_seeds.iter().map(|s| Var::Held(*s)));
            }
            for v in vars {
                let name = format!("{}{}", c.name, var_suffix(&v));
                if !case_matches(sel, &c.name, &name) {
                    continue;
                }
                let seed = if let Var::Held(s) = v { s } else { cx.visible_seed };
                out.push(Planned {
                    staged: StagedCase { name, layer: "L1".into(), module: c.module.clone(), run: c.run.clone(), inputs: BTreeMap::new(), outputs: c.expect.keys().cloned().collect(), iters: 0, seed },
                    base: c.name.clone(),
                    var: v,
                });
            }
        }
    }
    let runner_ok = sel.module.as_deref().map(|m| m == "runner").unwrap_or(true) && !sel.fast;
    let iters = cx.spec.as_ref().map(|s| s.k.max(1)).unwrap_or(1);
    if runner_ok && sel.layers.iter().any(|l| l == "L2") {
        let mut seeds = vec![(cx.visible_seed, false)];
        seeds.extend(cx.heldout_seeds.iter().map(|s| (*s, true)));
        for (s, held) in seeds {
            let name = format!("l2/seed{s}");
            if !case_matches(sel, &name, &name) {
                continue;
            }
            let outputs = l2_names(cx, s, held);
            out.push(Planned {
                staged: StagedCase { name: name.clone(), layer: "L2".into(), module: "runner".into(), run: vec![], inputs: BTreeMap::new(), outputs, iters, seed: s },
                base: name,
                var: if held { Var::Held(s) } else { Var::Visible },
            });
        }
    }
    if runner_ok && sel.layers.iter().any(|l| l == "L3") && case_matches(sel, "l3", "l3") {
        let outputs = l3_names(cx);
        out.push(Planned {
            staged: StagedCase { name: "l3".into(), layer: "L3".into(), module: "runner".into(), run: vec![], inputs: BTreeMap::new(), outputs, iters, seed: cx.visible_seed },
            base: "l3".into(),
            var: Var::Visible,
        });
    }
    Ok(out)
}

/// Truth names L2 compares: outputs of the spec's env-step functions present in that seed's file.
/// Reference calls made before training for the function of truth name `tn` (`<fn>/out/<x>@<c>`).
fn pre_calls(cx: &Ctx, tn: &str) -> u64 {
    let f = tn.split('/').next().unwrap_or("");
    cx.spec.as_ref().and_then(|s| s.step_fns.iter().find(|x| x.name == f)).map(|x| x.calls_before_training).unwrap_or(0)
}

/// Reference tensor recorded by native L2 call `tn`: setup kernels made the pre-training calls, so the
/// binary's call `c` (counted from the first training step) is the reference's `c + calls_before_training`.
fn ref_name(cx: &Ctx, tn: &str) -> String {
    let (b, c) = tn.rsplit_once('@').unwrap_or((tn, "0"));
    format!("{b}@{}", c.parse::<u64>().unwrap_or(0) + pre_calls(cx, tn))
}

fn l2_names(cx: &mut Ctx, seed: u64, held: bool) -> Vec<String> {
    let fns: Vec<String> = cx.spec.as_ref().map(|s| s.step_fns.iter().filter(|f| f.clock == "env_step").map(|f| format!("{}/out/", f.name)).collect()).unwrap_or_default();
    // only tensors some contract buffer holds (the binary records exactly those)
    let mapped: BTreeSet<String> = crate::codegen::l2_outputs(&cx.contract).into_values().flatten().map(|(t, _)| t).collect();
    let p = cx.hi_path(seed, held);
    let mut v: Vec<String> = cx
        .file(&p)
        .map(|f| f.keys().filter(|k| fns.iter().any(|p| k.starts_with(p.as_str())) && (mapped.is_empty() || mapped.contains(k.split('@').next().unwrap_or("")))).cloned().collect())
        .unwrap_or_default();
    // native names: call numbers counted from the first training step
    let v0 = std::mem::take(&mut v);
    v = v0
        .into_iter()
        .filter(|k| call_of(k) >= pre_calls(cx, k))
        .map(|k| {
            let (b, c) = k.rsplit_once('@').unwrap_or((&k, "0"));
            format!("{b}@{}", c.parse::<u64>().unwrap_or(0) - pre_calls(cx, &k))
        })
        .collect();
    v.sort_by_key(|k| (k.split('@').next().unwrap_or("").to_string(), call_of(k)));
    v
}

fn l3_names(cx: &mut Ctx) -> Vec<String> {
    let from_spec: Vec<String> = cx.spec.as_ref().map(|s| s.invariants.iter().map(|i| i.name.clone()).collect()).unwrap_or_default();
    if !from_spec.is_empty() {
        return from_spec;
    }
    let p = cx.truth_dir.join("l3.safetensors");
    cx.file(&p).map(|f| f.keys().cloned().collect()).unwrap_or_default()
}

fn call_of(name: &str) -> u64 {
    name.rsplit_once('@').and_then(|(_, c)| c.parse().ok()).unwrap_or(0)
}

// =====================================================================================
// stage
// =====================================================================================
/// Starting value of an L2 buffer with `truth: <fn>/in|out/<x>`. One call's tensor is the whole buffer
/// (`@0`, the state setup produced), unless the buffer holds R > 1 such tensors (one per env, the reference
/// stepping its envs one call at a time): then row r is the input of the first training call of env r,
/// `in@(pre + r*stride)` with `stride` = training calls per step / R (envs stepped in order within a step).
fn l2_start(cx: &mut Ctx, hi: &Path, b: &crate::contract_types::Buffer, tn: &str) -> Res<Option<T>> {
    let Some(t0) = cx.tensor(hi, &format!("{tn}@0")) else { return Ok(None) };
    let shape: Vec<usize> = b.shape.iter().map(|d| cx.contract.eval(d).map(|x| x as usize)).collect::<Res<_>>()?;
    let numel: usize = shape.iter().product();
    let per = t0.numel().max(1);
    if numel == per || numel % per != 0 || !tn.contains("/in/") {
        return Ok(Some(cx.unmask(tn, t0)));
    }
    let rows = numel / per;
    let f = tn.split('/').next().unwrap_or("");
    let (pre, per_step) = cx
        .spec
        .as_ref()
        .and_then(|s| s.step_fns.iter().find(|x| x.name == f).map(|x| (x.calls_before_training, x.calls.saturating_sub(x.calls_before_training) / s.k.max(1))))
        .unwrap_or((0, rows as u64));
    let stride = (per_step / rows as u64).max(1);
    let mut v = Vec::with_capacity(numel);
    for r in 0..rows as u64 {
        let n = format!("{tn}@{}", pre + r * stride);
        let t = cx.tensor(hi, &n).ok_or(format!("L2 start: truth `{n}` (row {r} of buffer {}) missing in {}", b.name, hi.display()))?;
        v.extend(cx.unmask(tn, t).to_f64());
    }
    Ok(Some(T::from_f64(t0.dtype, shape, &v)))
}

fn stage(cx: &mut Ctx, plan: &mut [Planned], in_dir: &Path, replay: &[String]) -> Res {
    if in_dir.exists() {
        std::fs::remove_dir_all(in_dir).map_err(|e| format!("{}: {e}", in_dir.display()))?;
    }
    std::fs::create_dir_all(in_dir.join("inputs")).map_err(|e| e.to_string())?;
    let mut rng_seeds = BTreeSet::new();
    let l1: BTreeMap<String, L1Case> = cx.contract.l1_cases.iter().map(|c| (c.name.clone(), c.clone())).collect();
    for p in plan.iter_mut() {
        let held = matches!(p.var, Var::Held(_));
        let hi = cx.hi_path(p.staged.seed, held);
        let mut ins = Tensors::new();
        match p.staged.layer.as_str() {
            "L1" => {
                let c = &l1[&p.base];
                for (k, tn0) in &c.inputs {
                    let tn = var_tn(cx, &p.var, k, &c.inputs, tn0);
                    let t = cx.tensor(&hi, tn).ok_or(format!("truth tensor `{tn}` (case {}, input {k}) not in {}\nhint: tfa baseline records it; check the contract's l1_cases names", p.staged.name, hi.display()))?;
                    let t = cx.unmask(tn, t);
                    ins.insert(k.clone(), to_buffer_dtype(cx, k, apply_var(cx, &p.var, k, t)));
                }
                if replay.contains(&p.staged.module) {
                    let mut o = Tensors::new();
                    for (k, tn0) in &c.expect {
                        let tn = var_tn(cx, &p.var, k, &c.expect, tn0);
                        if let Some(t) = cx.tensor(&hi, tn) {
                            o.insert(k.clone(), apply_var(cx, &p.var, k, t));
                        }
                    }
                    st::write(&in_dir.join("replay").join(format!("{}.safetensors", p.staged.name)), &o)?;
                }
            }
            "L2" => {
                for b in cx.contract.buffers.clone() {
                    if let Some(tn) = &b.truth {
                        if let Some(t) = l2_start(cx, &hi, &b, tn)? {
                            ins.insert(b.name.clone(), to_buffer_dtype(cx, &b.name, t));
                        }
                    } else if let (Some(v), Some(dt)) = (b.init, cx.dtype(&b.name)) {
                        let shape: Vec<usize> = b.shape.iter().map(|d| cx.contract.eval(d).map(|x| x as usize)).collect::<Res<_>>()?;
                        let n: usize = shape.iter().product();
                        ins.insert(b.name.clone(), T::from_f64(dt, shape, &vec![v; n]));
                    }
                }
            }
            _ => {}
        }
        let rel = format!("inputs/{}.safetensors", p.staged.name.replace('/', "_"));
        if !ins.is_empty() {
            st::write(&in_dir.join(&rel), &ins)?;
        }
        p.staged.inputs = ins.keys().map(|k| (k.clone(), format!("{rel}#{k}"))).collect();
        rng_seeds.insert(p.staged.seed);
    }
    for s in rng_seeds {
        let src = cx.rng_dir.join(format!("seed{s}.safetensors"));
        if src.exists() {
            let d = in_dir.join("rng");
            std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
            std::fs::copy(&src, d.join(format!("seed{s}.safetensors"))).map_err(|e| e.to_string())?;
        }
    }
    if !replay.is_empty() {
        // L2/L3 oracle: the recorded runs themselves
        let d = in_dir.join("replay");
        std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
        for (src, dst) in [(cx.truth_dir.clone(), "truth"), (cx.heldout_dir.clone(), "heldout")] {
            if let Ok(rd) = std::fs::read_dir(&src) {
                std::fs::create_dir_all(d.join(dst)).map_err(|e| e.to_string())?;
                for f in rd.flatten() {
                    let _ = std::fs::copy(f.path(), d.join(dst).join(f.file_name()));
                }
            }
        }
    }
    let cases = StagedCases { cases: plan.iter().map(|p| p.staged.clone()).collect(), replay: replay.to_vec(), rng_dir: "rng".into() };
    // writers may add fields: L1 cases also carry the contract's `index` (enclosing repeat index) and
    // `rng_calls` (every RNG site of the case's kernels -> call whose draws to inject; unlisted = 0)
    let mut v = serde_json::to_value(&cases).map_err(|e| e.to_string())?;
    if let Some(arr) = v["cases"].as_array_mut() {
        for (c, p) in arr.iter_mut().zip(plan.iter()) {
            if p.staged.layer != "L1" {
                continue;
            }
            let lc = &l1[&p.base];
            let mut calls: BTreeMap<String, u32> = BTreeMap::new();
            for k in &lc.run {
                if let Some(kk) = cx.contract.kernel(k) {
                    for site in &kk.rng {
                        calls.insert(site.clone(), 0);
                    }
                }
            }
            calls.extend(lc.rng_calls.iter().map(|(k, v)| (k.clone(), *v)));
            c["index"] = json!(lc.index);
            c["rng_calls"] = json!(calls);
        }
    }
    crate::util::write_json(&in_dir.join("cases.json"), &v)
}

// =====================================================================================
// run the native binary (separate process)
// =====================================================================================
fn run_native(env: &Env, bin: &Path, in_dir: &Path, out_dir: &Path, flags_off: &str, replay: &[String]) -> Res<String> {
    if out_dir.exists() {
        std::fs::remove_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    }
    // a path (relative to the project) or a command line such as `python fake_native.py`
    let p = env.path(bin);
    let s = if p.is_file() { format!("\"{}\"", p.display()) } else { bin.to_string_lossy().to_string() };
    let mut c = crate::util::command_from(&s, &env.project)?;
    c.arg("--fta-verify")
        .env("FTA_VERIFY_IN", in_dir)
        .env("FTA_VERIFY_OUT", out_dir)
        .env("FTA_OFF", flags_off)
        .env("FTA_REPLAY_MODULES", replay.join(","))
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let timeout: f64 = std::env::var("FTA_VERIFY_TIMEOUT").ok().and_then(|v| v.parse().ok()).unwrap_or(1800.0);
    let _gpu = crate::util::gpu_lock();
    c.env("FTA_GPU_LOCK_HELD", "1");
    let mut ch = c.spawn().map_err(|e| format!("cannot start `{s} --fta-verify`: {e}"))?;
    let t0 = std::time::Instant::now();
    loop {
        if ch.try_wait().map_err(|e| e.to_string())?.is_some() {
            break;
        }
        if t0.elapsed().as_secs_f64() > timeout {
            let _ = ch.kill();
            return Err(format!("`{s} --fta-verify` exceeded {timeout} s (FTA_VERIFY_TIMEOUT)"));
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let o = ch.wait_with_output().map_err(|e| e.to_string())?;
    let mut tail = String::from_utf8_lossy(&o.stderr).to_string();
    if !o.status.success() {
        tail = format!("exit {:?}: {}", o.status.code(), crate::util::clip(tail.trim(), 400));
    }
    Ok(tail)
}

// =====================================================================================
// compare
// =====================================================================================
#[derive(Debug, Clone, Default)]
struct BufCmp {
    key: String,
    ok: bool,
    missing: bool,
    shape_bad: Option<String>,
    sentinel: usize,
    total: usize,
    unchanged_from_input: bool,
    bad_envs: BTreeSet<usize>,
    first: Option<(usize, Vec<u64>, f64, f64, f64, f64)>, // flat, index, got, want, err, limit
    max_ratio: f64,
    env_axis: Option<usize>,
}

enum Lo {
    Elem(T),
    MaxAbs(f64),
    None,
}

#[allow(clippy::too_many_arguments)]
fn compare_buf(key: &str, out: Option<&T>, hi: &T, lo: &Lo, dtype: DType, skip_env: Option<(usize, usize)>, input: Option<&T>, env_axis: Option<usize>, env_filter: Option<usize>, mask: Option<&BTreeSet<usize>>) -> BufCmp {
    let mut r = BufCmp { key: key.into(), env_axis, ..Default::default() };
    let Some(out) = out else {
        r.missing = true;
        return r;
    };
    let squeeze = |s: &[usize]| s.iter().copied().filter(|&d| d != 1).collect::<Vec<_>>();
    if out.numel() != hi.numel() || squeeze(&out.shape) != squeeze(&hi.shape) {
        r.shape_bad = Some(format!("shape {:?} (want {:?})", out.shape, hi.shape));
        return r;
    }
    let n = hi.numel();
    r.total = n;
    let exact = !dtype.is_float();
    let tol = crate::numerics::default_tol(match dtype {
        DType::F64 => crate::numerics::DType::F64,
        DType::F16 => crate::numerics::DType::F16,
        DType::Bf16 => crate::numerics::DType::BF16,
        _ => crate::numerics::DType::F32,
    });
    let mut all_same_as_input = input.map(|i| i.numel() == n).unwrap_or(false);
    let mut any_diff_truth_input = false;
    let env_of = |i: usize| env_axis.map(|a| hi.axis_index(a, i));
    for i in 0..n {
        if mask.is_some_and(|m| m.contains(&i)) {
            continue;
        }
        let g = out.get(i);
        let w = hi.get(i);
        if let (Some(inp), true) = (input, all_same_as_input) {
            let x = inp.get(i);
            if !((x as f32) == (g as f32) || (x.is_nan() && g.is_nan())) {
                all_same_as_input = false;
            }
            if !((x as f32) == (w as f32) || (x.is_nan() && w.is_nan())) {
                any_diff_truth_input = true;
            }
        }
        let e = env_of(i);
        let sent = out.a5(i) || (g.is_nan() && !w.is_nan());
        if sent {
            r.sentinel += 1;
        }
        let skipped = matches!((skip_env, e), (Some((ax, se)), Some(ee)) if Some(ax) == env_axis && se == ee);
        if skipped && !sent && g.is_finite() == w.is_finite() {
            continue;
        }
        if let (Some(f), Some(ee)) = (env_filter, e) {
            if f != ee && !sent {
                continue;
            }
        }
        let (err, limit) = if w.is_nan() || g.is_nan() {
            (if w.is_nan() && g.is_nan() { 0.0 } else { f64::INFINITY }, 0.0)
        } else if w.is_infinite() || g.is_infinite() {
            (if w == g { 0.0 } else { f64::INFINITY }, 0.0)
        } else if exact {
            ((g - w).abs(), 0.0)
        } else {
            let lim = match lo {
                Lo::Elem(l) => K * (l.get(i) - w).abs() + ATOL_ULP * ulp_of(w, dtype),
                Lo::MaxAbs(m) => K * m + ATOL_ULP * ulp_of(w, dtype),
                Lo::None => (tol.atol + tol.rtol * w.abs()).max(tol.ulp as f64 * ulp_of(w, dtype)),
            };
            ((g - w).abs(), if lim.is_finite() { lim } else { 0.0 })
        };
        if err > limit {
            if let Some(ee) = e {
                r.bad_envs.insert(ee);
            }
            let ratio = if limit > 0.0 { err / limit } else { f64::INFINITY };
            r.max_ratio = r.max_ratio.max(ratio);
            if r.first.is_none() {
                r.first = Some((i, hi.unravel(i), g, w, err, limit));
            }
        }
    }
    r.unchanged_from_input = all_same_as_input && any_diff_truth_input;
    r.ok = r.first.is_none() && r.sentinel == 0;
    r
}

#[derive(Debug, Clone)]
struct VarResult {
    name: String,
    var: Var,
    pass: bool,
    bufs: Vec<BufCmp>,
    error: Option<String>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct CaseResult {
    base: String,
    layer: String,
    module: String,
    pass: bool,
    mismatch: Option<Mismatch>,
    vars: Vec<VarResult>,
    details: J,
}

fn owner_of(cx: &Ctx, module: &str, run: &[String]) -> String {
    let dir = cx.contract.modules.get(module).map(|m| m.dir.clone()).unwrap_or_else(|| module.to_string());
    match run.first() {
        Some(k) => format!("{}/{dir}/kernels/{k}.cu", paths::NATIVE),
        None => format!("{}/{dir}/src/lib.rs", paths::NATIVE),
    }
}

fn compare_l1(cx: &mut Ctx, case: &L1Case, vars: &[&Planned], out_dir: &Path, done: &VerifyDone, sel: &Sel) -> CaseResult {
    let mut vr = vec![];
    let uses_rng = cx.case_uses_rng(case);
    for p in vars {
        let held = matches!(p.var, Var::Held(_));
        let hi_p = cx.hi_path(p.staged.seed, held);
        let lo_p = cx.lo_path(p.staged.seed);
        let vis_lo = cx.lo_path(cx.visible_seed);
        let vis_hi = cx.hi_path(cx.visible_seed, false);
        let of = out_dir.join(format!("{}.safetensors", p.staged.name));
        let outs = st::read(&of).ok();
        let mut r = VarResult { name: p.staged.name.clone(), var: p.var.clone(), pass: true, bufs: vec![], error: done.errors.get(&p.staged.name).cloned() };
        if r.error.is_some() {
            r.pass = false;
        }
        for (k, tn0) in &case.expect {
            let tn = var_tn(cx, &p.var, k, &case.expect, tn0);
            let ax = cx.env_axis(k);
            let dt = cx.dtype(k).unwrap_or(DType::F32);
            let Some(hi) = cx.tensor(&hi_p, tn) else {
                r.pass = false;
                r.error.get_or_insert(format!("truth `{tn}` missing in {}", hi_p.display()));
                continue;
            };
            let hi = apply_var(cx, &p.var, k, hi);
            let lo = match cx.tensor(&lo_p, tn) {
                Some(l) if l.numel() == hi.numel() => Lo::Elem(apply_var(cx, &p.var, k, l)),
                _ => match (cx.tensor(&vis_lo, tn), cx.tensor(&vis_hi, tn)) {
                    (Some(l), Some(h)) if l.numel() == h.numel() => Lo::MaxAbs((0..l.numel()).map(|i| (l.get(i) - h.get(i)).abs()).filter(|x| x.is_finite()).fold(0.0, f64::max)),
                    _ => Lo::None,
                },
            };
            // in-place buffer: the input staged under the same key
            let input = case.inputs.get(k).map(|itn| var_tn(cx, &p.var, k, &case.inputs, itn)).and_then(|itn| cx.tensor(&hi_p, itn)).map(|t| apply_var(cx, &p.var, k, t));
            let skip = match p.var {
                Var::Env { e, .. } if uses_rng => ax.map(|a| (a, e)),
                _ => None,
            };
            let mask = cx.mask(tn).cloned();
            let b = compare_buf(k, outs.as_ref().and_then(|o| o.get(k)), &hi, &lo, dt, skip, input.as_ref(), ax, sel.env_filter, mask.as_ref());
            if !b.ok {
                r.pass = false;
            }
            r.bufs.push(b);
        }
        if outs.is_none() && r.error.is_none() {
            r.error = Some(format!("{} not written", of.display()));
        }
        vr.push(r);
    }
    let pass = !vr.is_empty() && vr.iter().all(|v| v.pass);
    let mismatch = if pass { None } else { Some(l1_mismatch(cx, case, &vr, uses_rng)) };
    let details = json!(vr.iter().map(|v| json!({"case": v.name, "pass": v.pass, "error": v.error,
        "buffers": v.bufs.iter().map(|b| json!({"buffer": b.key, "ok": b.ok, "missing": b.missing, "shape": b.shape_bad, "sentinel": b.sentinel, "total": b.total,
            "bad_envs": b.bad_envs, "max_err_over_limit": if b.max_ratio.is_finite() { json!(b.max_ratio) } else { json!("inf") }})).collect::<Vec<_>>()})).collect::<Vec<_>>());
    CaseResult { base: case.name.clone(), layer: "L1".into(), module: case.module.clone(), pass, mismatch, vars: vr, details }
}

fn l1_mismatch(cx: &Ctx, case: &L1Case, vr: &[VarResult], uses_rng: bool) -> Mismatch {
    let vis_ok = vr.iter().filter(|v| v.var == Var::Visible).all(|v| v.pass);
    let env_ok = vr.iter().filter(|v| matches!(v.var, Var::Env { .. })).all(|v| v.pass);
    // priority: errors/missing/sentinel anywhere, then visible, env, held-out
    let pick = vr
        .iter()
        .find(|v| !v.pass && (v.error.is_some() || v.bufs.iter().any(|b| b.missing || b.sentinel > 0 || b.shape_bad.is_some())))
        .or_else(|| vr.iter().find(|v| !v.pass && v.var == Var::Visible))
        .or_else(|| vr.iter().find(|v| !v.pass && matches!(v.var, Var::Env { .. })))
        .or_else(|| vr.iter().find(|v| !v.pass))
        .unwrap();
    let b = pick.bufs.iter().find(|b| !b.ok);
    let mut m = Mismatch { layer: "L1".into(), case: pick.name.clone(), module: case.module.clone(), owner: owner_of(cx, &case.module, &case.run), ..Default::default() };
    let mut env_for_repro = None;
    let hint;
    match b {
        None => {
            hint = format!("binary error: {}", crate::util::clip(pick.error.as_deref().unwrap_or("?"), 120));
        }
        Some(b) => {
            m.buffer = Some(split_key(&b.key).0);
            m.tensor = b.key.clone();
            if let Some((_, idx, g, w, err, lim)) = &b.first {
                m.index = idx.clone();
                m.got = *g;
                m.want = *w;
                m.err = *err;
                m.limit = *lim;
                if let Some(a) = b.env_axis {
                    m.env = idx.get(a).copied();
                }
            }
            hint = if b.missing {
                "output missing in verify_out -> the case did not write this buffer".to_string()
            } else if let Some(s) = &b.shape_bad {
                format!("wrong {s} -> problem size is fixed by the spec")
            } else if b.sentinel > 0 && b.sentinel == b.total {
                "sentinel left -> output never written".to_string()
            } else if b.sentinel > 0 {
                format!("sentinel left in {}/{} elements -> part of the output never written (grid/bounds)", b.sentinel, b.total)
            } else if b.unchanged_from_input {
                "output equals its input -> the kernel did not run (in-place buffer unchanged)".to_string()
            } else {
                match &pick.var {
                    Var::Visible if b.bad_envs.len() == 1 && cx.n_env.unwrap_or(1) > 1 => {
                        let e = *b.bad_envs.iter().next().unwrap();
                        env_for_repro = Some(e);
                        format!("only env {e} differs -> per-env indexing")
                    }
                    Var::Visible if b.max_ratio < 10.0 => "close but beyond tolerance -> accumulate in fp32 / follow the reference's operation order".to_string(),
                    Var::Visible => "wrong values -> compare the slot with spec.yaml".to_string(),
                    Var::Env { e, src } => {
                        let others: Vec<usize> = b.bad_envs.iter().copied().filter(|x| x != e).collect();
                        if let Some(f) = others.first() {
                            env_for_repro = Some(*f);
                            format!("changing env {e}'s inputs changed env {f} -> envs are not independent (cross-batch leakage / shared state)")
                        } else {
                            env_for_repro = Some(*e);
                            format!("env {e} got env {src}'s inputs but not its result -> result does not depend on its own inputs (cached)")
                        }
                    }
                    Var::Held(s) if vis_ok && env_ok => format!("heldout only (seed {s}) -> result does not depend on inputs (cached / overfit to the visible seed)"),
                    Var::Held(s) => format!("held-out seed {s} also fails"),
                }
            };
        }
    }
    let hint = if uses_rng && b.map(|b| !b.missing && b.sentinel == 0).unwrap_or(false) && pick.var == Var::Visible && !hint.starts_with("only env") {
        format!("{hint}; case injects RNG ({}) -> draw from the injected stream, not native Philox", case.rng_calls.keys().cloned().collect::<Vec<_>>().join(","))
    } else {
        hint
    };
    m.hint = hint;
    m.reproduce = match env_for_repro {
        Some(e) => format!("tfa verify --case {}#{e} --run native/run", pick.name),
        None => format!("tfa verify --case {} --run native/run", pick.name),
    };
    if m.env.is_none() {
        m.env = env_for_repro.map(|e| e as u64);
    }
    m
}

/// `<fn>/out/<x>/all@<launch>`: a buffer holding R consecutive reference calls, recorded whole after each
/// launch (codegen `<buf>[*]`) -> `<fn>/out/<x>@<launch*R + j>`, one tensor per call, in buffer row-major order.
fn split_all(cx: &mut Ctx, hi_p: &Path, outs: Tensors) -> Tensors {
    let mut r = Tensors::new();
    for (k, t) in outs {
        let Some((name, l)) = k.rsplit_once("/all@").and_then(|(n, l)| Some((n.to_string(), l.parse::<u64>().ok()?))) else {
            r.insert(k, t);
            continue;
        };
        let per = cx.tensor(hi_p, &ref_name(cx, &format!("{name}@0"))).map(|h| (h.numel(), h.shape.clone()));
        let Some((per, shape)) = per.filter(|(n, _)| *n > 0 && t.numel() % *n == 0) else {
            r.insert(k, t);
            continue;
        };
        let n = (t.numel() / per) as u64;
        let v = t.to_f64();
        for j in 0..n {
            let c = &v[j as usize * per..(j as usize + 1) * per];
            r.insert(format!("{name}@{}", l * n + j), T::from_f64(t.dtype, shape.clone(), c));
        }
    }
    r
}

fn compare_l2(cx: &mut Ctx, p: &Planned, out_dir: &Path, horizon: u64) -> CaseResult {
    let held = matches!(p.var, Var::Held(_));
    let hi_p = cx.hi_path(p.staged.seed, held);
    let lo_p = cx.lo_path(p.staged.seed);
    let of = out_dir.join(format!("{}.safetensors", p.staged.name));
    let outs = st::read(&of).ok().map(|o| split_all(cx, &hi_p, o));
    let mut m: Option<Mismatch> = None;
    let mut pools: BTreeMap<String, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    let mut ref_pools: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();
    let mut exact_n = 0;
    let mk = |tn: &str, hint: String| Mismatch {
        layer: "L2".into(),
        case: p.staged.name.clone(),
        module: "runner".into(),
        tensor: tn.into(),
        step: Some(call_of(tn)),
        owner: format!("{}/runner/src/lib.rs", paths::NATIVE),
        reproduce: format!("tfa verify --layers L2 --case {} --run native/run", p.staged.name),
        hint,
        ..Default::default()
    };
    if p.staged.outputs.is_empty() {
        m = Some(mk("", "no L2 truth (env-step function outputs) recorded -> run tfa baseline".into()));
    }
    for tn in &p.staged.outputs {
        let rn = ref_name(cx, tn);
        let Some(hi) = cx.tensor(&hi_p, &rn) else { continue };
        let got = outs.as_ref().and_then(|o| o.get(tn));
        let c = call_of(tn);
        if c < horizon {
            exact_n += 1;
            let vis_lo = cx.lo_path(cx.visible_seed);
            let vis_hi = cx.hi_path(cx.visible_seed, false);
            let lo = match cx.tensor(&lo_p, &rn) {
                Some(l) if l.numel() == hi.numel() => Lo::Elem(l),
                _ => match (cx.tensor(&vis_lo, &rn), cx.tensor(&vis_hi, &rn)) {
                    (Some(l), Some(h)) if l.numel() == h.numel() => Lo::MaxAbs((0..l.numel()).map(|i| (l.get(i) - h.get(i)).abs()).filter(|x| x.is_finite()).fold(0.0, f64::max)),
                    _ => Lo::None,
                },
            };
            // precision of the comparison = what the native computes in (its output dtype)
            let dt = got.map(|g| g.dtype).filter(|d| d.is_float()).unwrap_or(hi.dtype);
            let mask = cx.mask(&rn).cloned();
            let b = compare_buf(tn, got, &hi, &lo, dt, None, None, None, None, mask.as_ref());
            if !b.ok && m.is_none() {
                let hint = if b.missing {
                    "step output missing -> the binary did not record this step".into()
                } else if b.sentinel > 0 {
                    "sentinel left -> output never written".into()
                } else {
                    format!("diverges at step {c} < horizon {horizon} -> trajectory must match exactly there")
                };
                let mut mm = mk(tn, hint);
                if let Some((_, idx, g, w, err, lim)) = &b.first {
                    mm.index = idx.clone();
                    mm.got = *g;
                    mm.want = *w;
                    mm.err = *err;
                    mm.limit = *lim;
                    mm.env = idx.first().copied();
                }
                m = Some(mm);
            }
        } else {
            let base = tn.split('@').next().unwrap_or(tn).to_string();
            let mask = cx.mask(&rn).cloned().unwrap_or_default();
            let keep = |v: Vec<f64>| -> Vec<f64> { v.into_iter().enumerate().filter(|(i, _)| !mask.contains(i)).map(|(_, x)| x).collect() };
            // the reference's own spread after the horizon: its recorded seeds over the same calls
            let mut seeds: Vec<(u64, bool)> = vec![(cx.visible_seed, false)];
            seeds.extend(cx.heldout_seeds.iter().map(|x| (*x, true)));
            for (i, (sd, held)) in seeds.into_iter().enumerate() {
                let hp = cx.hi_path(sd, held);
                if let Some(t) = cx.tensor(&hp, &rn) {
                    let r = ref_pools.entry(base.clone()).or_default();
                    if r.len() <= i {
                        r.resize(i + 1, vec![]);
                    }
                    r[i].extend(keep(t.to_f64()));
                }
            }
            let e = pools.entry(base).or_default();
            e.1.extend(keep(hi.to_f64()));
            match got {
                Some(g) if g.numel() == hi.numel() => e.0.extend(keep(g.to_f64())),
                _ => {
                    if m.is_none() {
                        m = Some(mk(tn, "step output missing after the horizon -> the binary must keep recording".into()));
                    }
                }
            }
        }
    }
    let mut ks = serde_json::Map::new();
    for (base, (a, b)) in &pools {
        let (d, pv) = ks_2samp(a, b);
        // steps of one trajectory are not iid: a bare KS p-value rejects the reference against its own
        // other seeds. With >= 2 recorded seeds the bound is the largest KS distance between them.
        let rp: Vec<&Vec<f64>> = ref_pools.get(base).map(|v| v.iter().filter(|x| !x.is_empty()).collect()).unwrap_or_default();
        let d_ref = if rp.len() >= 2 {
            let mut mx = 0.0f64;
            for i in 0..rp.len() {
                for j in i + 1..rp.len() {
                    mx = mx.max(ks_2samp(rp[i], rp[j]).0);
                }
            }
            Some(mx)
        } else {
            None
        };
        // native = one more exchangeable run: its median distance to the reference seeds (as in L3), not
        // its distance to one seed (that alone exceeds the max of 3 reference pairs ~1 time in 4 by chance)
        let d_med = if rp.len() >= 2 {
            let mut v: Vec<f64> = rp.iter().map(|r| ks_2samp(a, r).0).collect();
            v.sort_by(|x, y| x.total_cmp(y));
            v[v.len() / 2]
        } else {
            d
        };
        ks.insert(base.clone(), json!({"d": d, "p": pv, "n": a.len(), "d_native_median": d_med, "d_ref_seeds": d_ref, "ref_seeds": rp.len()}));
        let d = d_med;
        let bad = match d_ref { Some(r) => d > r, None => pv < KS_P };
        if bad && m.is_none() {
            let why = match d_ref { Some(r) => format!("KS distance {d:.4} > {r:.4}, the largest between the reference's own seeds"), None => format!("KS p={pv:.2e} < {KS_P}") };
            let mut mm = mk(base, format!("after the horizon the distribution of {base} differs ({why})"));
            mm.err = d;
            m = Some(mm);
        }
    }
    let pass = m.is_none();
    CaseResult { base: p.base.clone(), layer: "L2".into(), module: "runner".into(), pass, mismatch: m, vars: vec![], details: json!({"case": p.staged.name, "horizon": horizon, "exact_steps": exact_n, "ks": ks}) }
}

fn compare_l3(cx: &mut Ctx, p: &Planned, out_dir: &Path) -> CaseResult {
    let tp = cx.truth_dir.join("l3.safetensors");
    let truth = cx.file(&tp).cloned();
    let outs = st::read(&out_dir.join("l3.safetensors")).ok();
    let mut m = None;
    let mut ks = serde_json::Map::new();
    let mk = |tn: &str, hint: String| Mismatch {
        layer: "L3".into(),
        case: "l3".into(),
        module: "runner".into(),
        tensor: tn.into(),
        owner: format!("{}/runner/src/lib.rs", paths::NATIVE),
        reproduce: "tfa verify --layers L3 --run native/run".into(),
        hint,
        ..Default::default()
    };
    if truth.is_none() || p.staged.outputs.is_empty() {
        m = Some(mk("", "no L3 truth (truth/l3.safetensors) -> run tfa baseline".into()));
    }
    for n in &p.staged.outputs {
        let Some(t) = truth.as_ref().and_then(|t| t.get(n)) else { continue };
        let Some(g) = outs.as_ref().and_then(|o| o.get(n)) else {
            if m.is_none() {
                m = Some(mk(n, format!("{n} missing in verify_out/l3.safetensors")));
            }
            continue;
        };
        let (a, b) = (g.to_f64(), t.to_f64());
        let (d, pv) = ks_2samp(&a, &b);
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        // the reference's own seed-to-seed spread (heldout/l3_seed<S>): episodes of one run are not iid,
        // so a KS p-value alone rejects the reference against itself. With >= 2 reference seeds the native
        // run passes when its median KS distance to them is within the largest distance between them.
        let mut refs: Vec<Vec<f64>> = vec![b.clone()];
        for s in cx.heldout_seeds.clone() {
            if let Some(v) = cx.file(&cx.heldout_dir.join(format!("l3_seed{s}.safetensors"))).and_then(|f| f.get(n)).map(|t| t.to_f64()) {
                refs.push(v);
            }
        }
        let calibrated = refs.len() >= 2;
        let (mut d_nat, mut d_ref) = (vec![], 0.0f64);
        for (i, r) in refs.iter().enumerate() {
            d_nat.push(ks_2samp(&a, r).0);
            for q in &refs[i + 1..] {
                d_ref = d_ref.max(ks_2samp(r, q).0);
            }
        }
        d_nat.sort_by(|x, y| x.total_cmp(y));
        let d_med = d_nat[d_nat.len() / 2];
        let ref_means: Vec<f64> = refs.iter().map(|r| mean(r)).collect();
        ks.insert(n.clone(), json!({"d": d, "p": pv, "native_mean": mean(&a), "ref_mean": mean(&b), "n_native": a.len(), "n_ref": b.len(),
            "ref_seeds": refs.len(), "d_native_median": d_med, "d_ref_max": d_ref, "ref_seed_means": ref_means}));
        let bad = if calibrated { d_med > d_ref } else { pv < KS_P };
        if bad && m.is_none() {
            let why = if calibrated { format!("KS distance {d_med:.3} to the reference seeds > {d_ref:.3} between them") } else { format!("KS p={pv:.2e}") };
            let mut mm = mk(n, format!("{n} distribution differs: mean {:.4} vs reference {:.4} ({why}; reference seed means {:?})", mean(&a), mean(&b), ref_means.iter().map(|x| (x * 10.0).round() / 10.0).collect::<Vec<_>>()));
            mm.got = mean(&a);
            mm.want = mean(&b);
            mm.err = d;
            m = Some(mm);
        }
    }
    CaseResult { base: "l3".into(), layer: "L3".into(), module: "runner".into(), pass: m.is_none(), mismatch: m, vars: vec![], details: json!({"ks": ks}) }
}

// =====================================================================================
// output
// =====================================================================================
fn g(x: f64) -> String {
    if x == 0.0 {
        "0".into()
    } else if x.is_infinite() {
        "inf".into()
    } else {
        format!("{x:.1e}")
    }
}

/// The R8 FAIL line of a mismatch.
pub fn fail_line(m: &Mismatch) -> String {
    let mut s = format!("FAIL {} {}.{}", m.layer, m.module, m.case);
    if let Some(b) = &m.buffer {
        s += &format!("  buffer={b}");
        if &m.tensor != b {
            s += &format!(" ({})", m.tensor);
        }
    } else if !m.tensor.is_empty() {
        s += &format!("  tensor={}", m.tensor);
    }
    if let Some(st) = m.step {
        s += &format!(" step={st}");
    }
    if let Some(e) = m.env {
        s += &format!(" env={e}");
    }
    if !m.index.is_empty() {
        s += &format!(" first_bad={:?}", m.index);
    }
    if m.err != 0.0 || m.limit != 0.0 {
        s += &format!(" err={} (limit {})", g(m.err), g(m.limit));
    }
    s
}

fn status_sha_path(env: &Env) -> PathBuf {
    env.path(".tfa/status.sha256")
}

fn write_status(env: &Env, a: &VerifyArgs, cx: &Ctx, results: &[CaseResult], authoritative: bool) -> Res<String> {
    let sp = env.path(&a.status);
    let shap = status_sha_path(env);
    let mut note = String::new();
    let mut st: Status = match std::fs::read(&sp) {
        Ok(bytes) => {
            let ok_writer = std::fs::read_to_string(&shap).map(|s| s.trim() == sha256(&bytes)).unwrap_or(false);
            match serde_json::from_slice::<Status>(&bytes) {
                Ok(mut s) if s.written_by == WRITER && ok_writer => {
                    s.written_by = WRITER.into();
                    s
                }
                Ok(mut s) => {
                    // not our last write (generated by `native new`, or edited): keep the case list, drop every pass
                    let edited = shap.exists();
                    for m in s.modules.values_mut() {
                        for c in &mut m.cases {
                            c.pass = false;
                        }
                    }
                    if edited {
                        note = "status.json was changed outside tfa verify -> every pass reset".into();
                    }
                    s
                }
                Err(_) => Status { modules: BTreeMap::new(), written_by: WRITER.into(), at: 0 },
            }
        }
        Err(_) => Status { modules: BTreeMap::new(), written_by: WRITER.into(), at: 0 },
    };
    for m in cx.contract.modules.keys() {
        st.modules.entry(m.clone()).or_insert_with(ModuleStatus::default);
    }
    for c in &cx.contract.l1_cases {
        let ms = st.modules.entry(c.module.clone()).or_default();
        if !ms.cases.iter().any(|x| x.name == c.name) {
            ms.cases.push(CaseStatus { name: c.name.clone(), layer: "L1".into(), pass: false, last_fail: None });
        }
    }
    for r in results {
        let ms = st.modules.entry(r.module.clone()).or_default();
        let idx = match ms.cases.iter().position(|x| x.name == r.base) {
            Some(i) => i,
            None => {
                ms.cases.push(CaseStatus { name: r.base.clone(), layer: r.layer.clone(), pass: false, last_fail: None });
                ms.cases.len() - 1
            }
        };
        let c = &mut ms.cases[idx];
        if r.pass {
            if authoritative {
                c.pass = true;
                c.last_fail = None;
            }
        } else {
            c.pass = false;
            c.last_fail = r.mismatch.as_ref().map(fail_line);
        }
    }
    st.written_by = WRITER.into();
    st.at = now();
    let text = serde_json::to_string_pretty(&st).map_err(|e| e.to_string())? + "\n";
    if let Some(d) = sp.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    let tmp = sp.with_extension("json.tmp");
    std::fs::write(&tmp, &text).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &sp).map_err(|e| e.to_string())?;
    if let Some(d) = shap.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    std::fs::write(&shap, sha256(text.as_bytes())).map_err(|e| e.to_string())?;
    Ok(note)
}

/// Result of one verification run (also used by bisect / flow).
pub struct RunResult {
    pub report: VerifyReport,
    pub text: String,
}

/// Everything `tfa verify` does; `write_status = false` for bisect trials.
pub fn verify(env: &Env, a: &VerifyArgs, may_write_status: bool) -> Res<RunResult> {
    let mut cx = load_ctx(env, a)?;
    let sel = sel_from(a);
    let in_dir = env.path(&a.in_dir);
    let out_dir = env.path(&a.out_dir);
    let flags_off: Vec<String> = a.flags_off.as_deref().unwrap_or("").split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    let replay: Vec<String> = a.replay.iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    let size_bad = check_problem_size(&cx);
    if !size_bad.is_empty() {
        let m = Mismatch { layer: "setup".into(), case: "problem_size".into(), module: "runner".into(), owner: paths::CONTRACT.into(), reproduce: "tfa contract check".into(), hint: format!("contract dims must equal spec problem_size: {}", size_bad.join(", ")), ..Default::default() };
        let rep = VerifyReport { verdict: "fail".into(), first_mismatch: Some(m.clone()), flags_off, replay, ..Default::default() };
        rt::save(&env.path(&a.out), &rep)?;
        return Ok(RunResult { text: format!("verify: FAIL setup\nFAIL setup problem size {}\nowner: {}   reproduce: tfa contract check\nhint: {}", size_bad.join(" "), m.owner, m.hint), report: rep });
    }
    let mut plan = plan(&mut cx, &sel)?;
    if plan.is_empty() && sel.module.is_some() && sel.case.is_none() {
        // a module whose kernels have no L1 case (e.g. logging copies): nothing to check in isolation;
        // L2/L3 of the whole step cover it
        let rep = VerifyReport { verdict: "pass".into(), flags_off, replay, ..Default::default() };
        rt::save(&env.path(&a.out), &rep)?;
        return Ok(RunResult { text: format!("verify: PASS  module {} has no L1 case; it is checked by L2/L3 of the full step", sel.module.clone().unwrap_or_default()), report: rep });
    }
    if plan.is_empty() {
        return Err(format!("no verification case selected (layers {:?}, module {:?}, case {:?})", sel.layers, sel.module, sel.case));
    }
    let staging = a.stage || a.run.is_some();
    if staging {
        stage(&mut cx, &mut plan, &in_dir, &replay)?;
        if a.stage {
            let data = json!({"staged": plan.len(), "dir": in_dir, "cases": plan.iter().map(|p| &p.staged.name).collect::<Vec<_>>()});
            let rep = VerifyReport { verdict: "staged".into(), flags_off, replay, ..Default::default() };
            let _ = data;
            return Ok(RunResult { report: rep, text: format!("staged {} cases in {} (inputs only)\nnext: native/run --fta-verify, then tfa verify", plan.len(), in_dir.display()) });
        }
    }
    let mut native_note = String::new();
    if let Some(bin) = &a.run {
        native_note = run_native(env, bin, &in_dir, &out_dir, &flags_off.join(","), &replay)?;
    }
    // freshness and completeness of what the binary wrote
    let staged: StagedCases = rt::load(&in_dir.join("cases.json")).map_err(|e| format!("{e}\nhint: tfa verify --stage, run native/run --fta-verify, then tfa verify (or pass --run native/run)"))?;
    let staged_names: BTreeSet<String> = staged.cases.iter().map(|c| c.name.clone()).collect();
    let done_p = out_dir.join("DONE");
    let done: Option<VerifyDone> = rt::load(&done_p).ok();
    let mtime = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    let stale = match (mtime(&done_p), mtime(&in_dir.join("cases.json"))) {
        (Some(d), Some(c)) => d < c,
        _ => false,
    };
    let mut setup_fail: Option<String> = None;
    if done.is_none() {
        setup_fail = Some(format!("no {} -> the binary did not finish --fta-verify{}", done_p.display(), if native_note.is_empty() { String::new() } else { format!(" ({native_note})") }));
    } else if stale {
        setup_fail = Some("verify_out/DONE is older than verify_in/cases.json -> rerun the binary on the staged cases".into());
    }
    let done = done.unwrap_or_default();
    let horizon: u64 = rt::load::<rt::Horizon>(&env.path(paths::HORIZON)).map(|h| h.h).unwrap_or(u64::MAX);

    let mut results: Vec<CaseResult> = vec![];
    if setup_fail.is_none() {
        let l1: BTreeMap<String, L1Case> = cx.contract.l1_cases.iter().map(|c| (c.name.clone(), c.clone())).collect();
        let mut order: Vec<String> = vec![];
        let mut groups: BTreeMap<String, Vec<Planned>> = BTreeMap::new();
        for p in &plan {
            if !groups.contains_key(&p.base) {
                order.push(p.base.clone());
            }
            groups.entry(p.base.clone()).or_default().push(p.clone());
        }
        for base in order {
            let ps = &groups[&base];
            for p in ps {
                if !staged_names.contains(&p.staged.name) {
                    setup_fail.get_or_insert(format!("case {} was not staged -> stage with the same selection (tfa verify --stage ...)", p.staged.name));
                }
            }
            let layer = ps[0].staged.layer.clone();
            match layer.as_str() {
                "L1" => {
                    let refs: Vec<&Planned> = ps.iter().collect();
                    results.push(compare_l1(&mut cx, &l1[&base], &refs, &out_dir, &done, &sel));
                }
                "L2" => results.push(compare_l2(&mut cx, &ps[0], &out_dir, horizon)),
                _ => results.push(compare_l3(&mut cx, &ps[0], &out_dir)),
            }
        }
        // an L1 case passes only with its held-out variants, when held-out truth exists at all
        if cx.heldout_seeds.is_empty() && !sel.fast {
            for r in results.iter_mut().filter(|r| r.layer == "L1" && r.pass) {
                r.pass = false;
                r.mismatch = Some(Mismatch { layer: "L1".into(), case: r.base.clone(), module: r.module.clone(), owner: ".tfa/baseline/heldout".into(), reproduce: "tfa baseline --heldout-seeds 2".into(), hint: "no held-out truth -> a case cannot pass without held-out seeds".into(), ..Default::default() });
            }
        }
    }
    let authoritative = sel.case.is_none() && !sel.fast && flags_off.is_empty() && replay.is_empty();
    let mut layers: BTreeMap<String, LayerResult> = BTreeMap::new();
    for l in ["L1", "L2", "L3"] {
        let rs: Vec<&CaseResult> = results.iter().filter(|r| r.layer == l).collect();
        let lr = if !sel.layers.iter().any(|x| x == l) || (rs.is_empty() && setup_fail.is_none()) {
            LayerResult { verdict: "skipped".into(), summary: String::new(), details: J::Null }
        } else {
            let np = rs.iter().filter(|r| r.pass).count();
            let v = if setup_fail.is_none() && np == rs.len() { "pass" } else { "fail" };
            LayerResult { verdict: v.into(), summary: format!("{np}/{}", rs.len()), details: json!(rs.iter().map(|r| json!({"case": r.base, "module": r.module, "pass": r.pass, "fail": r.mismatch.as_ref().map(fail_line), "hint": r.mismatch.as_ref().map(|m| &m.hint), "variants": r.details})).collect::<Vec<_>>()) }
        };
        layers.insert(l.into(), lr);
    }
    let first = results.iter().find_map(|r| r.mismatch.clone());
    let pass = setup_fail.is_none() && !results.is_empty() && results.iter().all(|r| r.pass);
    let rng_site = first.as_ref().filter(|m| m.hint.contains("injects RNG")).and_then(|m| cx.contract.l1_cases.iter().find(|c| m.case.starts_with(&c.name)).and_then(|c| c.rng_calls.keys().next().cloned()));
    let rep = VerifyReport { verdict: if pass { "pass" } else { "fail" }.into(), layers, first_mismatch: first.clone(), rng_site, flags_off: flags_off.clone(), replay: replay.clone() };
    // JSON has no NaN/inf: saved mismatch numbers are clamped (the FAIL line keeps the real values)
    let mut saved = rep.clone();
    if let Some(m) = saved.first_mismatch.as_mut() {
        let fin = |x: f64| if x.is_nan() { f64::MAX } else { x.clamp(f64::MIN, f64::MAX) };
        m.got = fin(m.got);
        m.want = fin(m.want);
        m.err = fin(m.err);
        m.limit = fin(m.limit);
    }
    rt::save(&env.path(&a.out), &saved)?;

    let mut note = String::new();
    let wrote = may_write_status && flags_off.is_empty() && replay.is_empty() && (setup_fail.is_none() || authoritative);
    if wrote {
        if setup_fail.is_some() {
            // nothing compared: the binary did not produce fresh output -> nothing may stay passed
            let fake: Vec<CaseResult> = plan
                .iter()
                .map(|p| CaseResult { base: p.base.clone(), layer: p.staged.layer.clone(), module: p.staged.module.clone(), pass: false, mismatch: None, vars: vec![], details: J::Null })
                .collect();
            note = write_status(env, a, &cx, &fake, false)?;
        } else {
            note = write_status(env, a, &cx, &results, authoritative)?;
        }
    }

    // ---- text (≤ 10 lines)
    let mut t = vec![];
    let lsum = |l: &str| rep.layers.get(l).map(|r| if r.summary.is_empty() { r.verdict.clone() } else { format!("{} {}", r.verdict, r.summary) }).unwrap_or_default();
    let mode = if !authoritative { " (partial: status pass not raised)" } else { "" };
    t.push(format!("verify: {}  L1 {}  L2 {}  L3 {}{mode}", rep.verdict.to_uppercase(), lsum("L1"), lsum("L2"), lsum("L3")));
    if let Some(s) = &setup_fail {
        t.push(format!("FAIL setup  {}", crate::util::clip(s, 200)));
        t.push(format!("reproduce: tfa verify --run {}", paths::RUN));
    } else if let Some(m) = &first {
        t.push(fail_line(m));
        t.push(format!("owner: {}   reproduce: {}", m.owner, m.reproduce));
        t.push(format!("hint: {}", m.hint));
        let more = results.iter().filter(|r| !r.pass).count();
        if more > 1 {
            t.push(format!("{} more failing case(s): {}", more - 1, results.iter().filter(|r| !r.pass).skip(1).take(6).map(|r| r.base.as_str()).collect::<Vec<_>>().join(", ")));
        }
    }
    if !flags_off.is_empty() || !replay.is_empty() {
        t.push(format!("flags off: [{}]  replay: [{}]  (status not written)", flags_off.join(","), replay.join(",")));
    }
    if !note.is_empty() {
        t.push(format!("note: {note}"));
    }
    t.push(format!("details: {}", a.out.display()));
    t.truncate(10);
    Ok(RunResult { report: rep, text: t.join("\n") })
}

pub fn run(env: &Env, a: &VerifyArgs) -> Res<Outcome> {
    let r = verify(env, a, true)?;
    let v = match r.report.verdict.as_str() {
        "pass" => "pass",
        "staged" => "info",
        _ => "fail",
    };
    Ok(Outcome::new(v, serde_json::to_value(&r.report).unwrap_or(J::Null), r.text))
}
