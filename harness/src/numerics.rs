//! Numeric equivalence: dtype-aware comparison of recorded vs candidate outputs.
//!
//! Value encoding inside JSON (written by the Python shim or any recorder):
//! - tensor: `{"$tensor": {"dtype": "f32", "shape": [2,3], "b64": "<raw little-endian bytes>"}}`
//!   or `{"$tensor": {"dtype": "f32", "shape": [3], "data": [1.0, "nan", "-inf"]}}`
//! - special scalar float: `{"$float": "nan" | "inf" | "-inf" | "-0"}`
//! - exception: `{"$error": "ValueError", "message": "..."}`
//! - tuple: `{"$tuple": [...]}`, bytes: `{"$bytes": "<b64>"}`
//!
//! Policy: floats are compared by `|e-a| <= atol + rtol*scale` OR ULP distance <= ulp, where scale is
//! `|e|` (elementwise) or `max|e|` over the tensor (peak-relative). NaN positions must match, ±inf exact,
//! ints/bools/strings/shape/dtype exact, `3` vs `3.0` is a type mismatch.
use crate::util::{b64_decode, b64_encode, Res};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value as J};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
}

impl DType {
    pub fn parse(s: &str) -> Option<DType> {
        Some(match s.to_lowercase().as_str() {
            "f64" | "float64" | "double" => DType::F64,
            "f32" | "float32" | "float" => DType::F32,
            "f16" | "float16" | "half" => DType::F16,
            "bf16" | "bfloat16" => DType::BF16,
            "i64" | "int64" => DType::I64,
            "i32" | "int32" => DType::I32,
            "i16" | "int16" => DType::I16,
            "i8" | "int8" => DType::I8,
            "u64" | "uint64" => DType::U64,
            "u32" | "uint32" => DType::U32,
            "u16" | "uint16" => DType::U16,
            "u8" | "uint8" => DType::U8,
            "bool" => DType::Bool,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            DType::F64 => "f64",
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::I64 => "i64",
            DType::I32 => "i32",
            DType::I16 => "i16",
            DType::I8 => "i8",
            DType::U64 => "u64",
            DType::U32 => "u32",
            DType::U16 => "u16",
            DType::U8 => "u8",
            DType::Bool => "bool",
        }
    }
    pub fn is_float(self) -> bool {
        matches!(self, DType::F64 | DType::F32 | DType::F16 | DType::BF16)
    }
    pub fn size(self) -> usize {
        match self {
            DType::F64 | DType::I64 | DType::U64 => 8,
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::F16 | DType::BF16 | DType::I16 | DType::U16 => 2,
            DType::I8 | DType::U8 | DType::Bool => 1,
        }
    }
}

// ------------------------------------------------------------------ half floats
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
pub fn f32_to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    if f.is_nan() {
        return 0x7fc0;
    }
    let r = ((u >> 16) & 1) + 0x7fff;
    (u.wrapping_add(r) >> 16) as u16
}
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | (e2 << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let e = ((x >> 23) & 0xff) as i32;
    let m = x & 0x7f_ffff;
    if e == 255 {
        return sign | 0x7c00 | if m != 0 { 0x200 } else { 0 };
    }
    let e16 = e - 127 + 15;
    if e16 >= 31 {
        return sign | 0x7c00;
    }
    if e16 <= 0 {
        if e16 < -10 {
            return sign;
        }
        let m = m | 0x80_0000;
        let shift = (14 - e16) as u32;
        let half = 1u32 << (shift - 1);
        let mut r = m >> shift;
        let rem = m & ((1 << shift) - 1);
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e16 as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && r & 1 == 1) {
        r += 1;
    }
    sign | r as u16
}

// ------------------------------------------------------------------ tensor
#[derive(Clone, Debug)]
pub enum Data {
    F(Vec<f64>),
    I(Vec<i128>),
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Tensor {
    pub fn len(&self) -> usize {
        match &self.data {
            Data::F(v) => v.len(),
            Data::I(v) => v.len(),
        }
    }
    pub fn to_json(&self) -> J {
        let mut bytes = Vec::with_capacity(self.len() * self.dtype.size());
        match &self.data {
            Data::F(v) => {
                for &x in v {
                    match self.dtype {
                        DType::F64 => bytes.extend_from_slice(&x.to_le_bytes()),
                        DType::F32 => bytes.extend_from_slice(&(x as f32).to_le_bytes()),
                        DType::F16 => bytes.extend_from_slice(&f32_to_f16(x as f32).to_le_bytes()),
                        DType::BF16 => bytes.extend_from_slice(&f32_to_bf16(x as f32).to_le_bytes()),
                        _ => {}
                    }
                }
            }
            Data::I(v) => {
                for &x in v {
                    match self.dtype {
                        DType::I64 => bytes.extend_from_slice(&(x as i64).to_le_bytes()),
                        DType::U64 => bytes.extend_from_slice(&(x as u64).to_le_bytes()),
                        DType::I32 => bytes.extend_from_slice(&(x as i32).to_le_bytes()),
                        DType::U32 => bytes.extend_from_slice(&(x as u32).to_le_bytes()),
                        DType::I16 => bytes.extend_from_slice(&(x as i16).to_le_bytes()),
                        DType::U16 => bytes.extend_from_slice(&(x as u16).to_le_bytes()),
                        DType::I8 => bytes.push(x as i8 as u8),
                        DType::U8 | DType::Bool => bytes.push(x as u8),
                        _ => {}
                    }
                }
            }
        }
        json!({"$tensor": {"dtype": self.dtype.name(), "shape": self.shape, "b64": b64_encode(&bytes)}})
    }
}

pub fn special_f64(s: &str) -> Option<f64> {
    match s.to_lowercase().as_str() {
        "nan" => Some(f64::NAN),
        "inf" | "+inf" | "infinity" => Some(f64::INFINITY),
        "-inf" | "-infinity" => Some(f64::NEG_INFINITY),
        "-0" | "-0.0" => Some(-0.0),
        _ => None,
    }
}

pub fn float_to_json(x: f64) -> J {
    if x.is_nan() {
        json!({"$float": "nan"})
    } else if x.is_infinite() {
        json!({"$float": if x > 0.0 { "inf" } else { "-inf" }})
    } else if x == 0.0 && x.is_sign_negative() {
        json!({"$float": "-0"})
    } else {
        json!(x)
    }
}

pub fn as_tensor(v: &J) -> Option<Res<Tensor>> {
    let t = v.as_object()?.get("$tensor")?;
    Some(parse_tensor(t))
}

fn parse_tensor(t: &J) -> Res<Tensor> {
    let dtype = t["dtype"].as_str().and_then(DType::parse).ok_or("tensor: unknown dtype")?;
    let shape: Vec<usize> = t["shape"].as_array().ok_or("tensor: shape missing")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
    let n: usize = shape.iter().product();
    let data = if let Some(b) = t["b64"].as_str() {
        let bytes = b64_decode(b)?;
        if bytes.len() != n * dtype.size() {
            return Err(format!("tensor: {} bytes for shape {:?} {}", bytes.len(), shape, dtype.name()));
        }
        let ch = bytes.chunks(dtype.size());
        match dtype {
            DType::F64 => Data::F(ch.map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()),
            DType::F32 => Data::F(ch.map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect()),
            DType::F16 => Data::F(ch.map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64).collect()),
            DType::BF16 => Data::F(ch.map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64).collect()),
            DType::I64 => Data::I(ch.map(|c| i64::from_le_bytes(c.try_into().unwrap()) as i128).collect()),
            DType::U64 => Data::I(ch.map(|c| u64::from_le_bytes(c.try_into().unwrap()) as i128).collect()),
            DType::I32 => Data::I(ch.map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i128).collect()),
            DType::U32 => Data::I(ch.map(|c| u32::from_le_bytes(c.try_into().unwrap()) as i128).collect()),
            DType::I16 => Data::I(ch.map(|c| i16::from_le_bytes([c[0], c[1]]) as i128).collect()),
            DType::U16 => Data::I(ch.map(|c| u16::from_le_bytes([c[0], c[1]]) as i128).collect()),
            DType::I8 => Data::I(ch.map(|c| c[0] as i8 as i128).collect()),
            DType::U8 | DType::Bool => Data::I(ch.map(|c| c[0] as i128).collect()),
        }
    } else if let Some(a) = t["data"].as_array() {
        if a.len() != n {
            return Err(format!("tensor: {} values for shape {:?}", a.len(), shape));
        }
        if dtype.is_float() {
            Data::F(a.iter().map(|x| x.as_f64().or_else(|| x.as_str().and_then(special_f64)).unwrap_or(f64::NAN)).collect())
        } else {
            Data::I(a.iter().map(|x| x.as_i64().map(|i| i as i128).or_else(|| x.as_u64().map(|u| u as i128)).or_else(|| x.as_bool().map(|b| b as i128)).unwrap_or(0)).collect())
        }
    } else {
        return Err("tensor: needs b64 or data".into());
    };
    Ok(Tensor { dtype, shape, data })
}

fn scalar_float(v: &J) -> Option<f64> {
    if let Some(s) = v.as_object().and_then(|o| o.get("$float")).and_then(|s| s.as_str()) {
        return special_f64(s);
    }
    None
}

// ------------------------------------------------------------------ policy
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Tol {
    pub atol: f64,
    pub rtol: f64,
    pub ulp: u64,
}

pub fn default_tol(d: DType) -> Tol {
    match d {
        DType::F64 => Tol { atol: 1e-12, rtol: 1e-12, ulp: 4 },
        DType::F32 => Tol { atol: 1e-6, rtol: 1e-6, ulp: 4 },
        DType::F16 | DType::BF16 => Tol { atol: 1e-2, rtol: 1e-2, ulp: 2 },
        _ => Tol { atol: 0.0, rtol: 0.0, ulp: 0 },
    }
}

/// Stored per unit (unit.json "tolerance"). Anything looser than the dtype default is reported as loosened.
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Policy {
    /// per-dtype overrides, key = dtype name ("f32", ...)
    pub per_dtype: BTreeMap<String, Tol>,
    /// scale = max|expected| over the tensor instead of |expected| per element
    pub peak_relative: bool,
    /// dtype used for plain JSON floats (default f64)
    pub json_float_dtype: Option<String>,
    /// treat -0.0 and 0.0 as different
    pub strict_zero_sign: bool,
    /// compare exception messages, not only the exception type
    pub messages: bool,
    /// required for any tolerance above 1e-3
    pub allow_large_tolerance: bool,
}

pub const LARGE_TOL: f64 = 1e-3;

impl Policy {
    pub fn tol(&self, d: DType) -> Tol {
        self.per_dtype.get(d.name()).copied().unwrap_or_else(|| default_tol(d))
    }
    pub fn json_dtype(&self) -> DType {
        self.json_float_dtype.as_deref().and_then(DType::parse).unwrap_or(DType::F64)
    }
    /// Human-readable list of every setting looser than the defaults.
    pub fn loosened(&self) -> Vec<String> {
        let mut v = vec![];
        for (k, t) in &self.per_dtype {
            if let Some(d) = DType::parse(k) {
                let def = default_tol(d);
                if t.atol > def.atol || t.rtol > def.rtol || t.ulp > def.ulp {
                    v.push(format!("{k} tolerance atol={} rtol={} ulp={} (default atol={} rtol={} ulp={})", t.atol, t.rtol, t.ulp, def.atol, def.rtol, def.ulp));
                }
            }
        }
        if self.peak_relative {
            v.push("peak-relative scale (max|expected| per tensor)".into());
        }
        if self.json_dtype() != DType::F64 {
            v.push(format!("plain JSON floats compared as {}", self.json_dtype().name()));
        }
        v
    }
    pub fn validate(&self) -> Res {
        for (k, t) in &self.per_dtype {
            if DType::parse(k).is_none() {
                return Err(format!("unknown dtype in tolerance: {k}"));
            }
            if (t.atol > LARGE_TOL || t.rtol > LARGE_TOL) && !self.allow_large_tolerance {
                return Err(format!("{k} tolerance {}/{} is above {LARGE_TOL}: needs --allow-large-tolerance (user decision)", t.atol, t.rtol));
            }
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ comparison
#[derive(Clone, Debug, Serialize)]
pub struct Mismatch {
    pub path: String,
    pub cause: String,
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
}

#[derive(Default, Debug, Clone, Serialize)]
pub struct Stats {
    pub floats_compared: u64,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub max_ulp: u64,
}

pub fn ulp_dist(a: f64, b: f64, d: DType) -> u64 {
    fn o64(x: f64) -> i128 {
        let b = x.to_bits() as i64;
        if b < 0 {
            (i64::MIN as i128) - (b as i128)
        } else {
            b as i128
        }
    }
    fn o32(x: f32) -> i64 {
        let b = x.to_bits() as i32;
        if b < 0 {
            (i32::MIN as i64) - (b as i64)
        } else {
            b as i64
        }
    }
    fn o16(b: u16) -> i64 {
        let b = b as i16;
        if b < 0 {
            (i16::MIN as i64) - (b as i64)
        } else {
            b as i64
        }
    }
    let r = match d {
        DType::F64 => (o64(a) - o64(b)).unsigned_abs(),
        DType::F32 => (o32(a as f32) - o32(b as f32)).unsigned_abs() as u128,
        DType::F16 => (o16(f32_to_f16(a as f32)) - o16(f32_to_f16(b as f32))).unsigned_abs() as u128,
        DType::BF16 => (o16(f32_to_bf16(a as f32)) - o16(f32_to_bf16(b as f32))).unsigned_abs() as u128,
        _ => 0,
    };
    r.min(u64::MAX as u128) as u64
}

pub struct Cmp<'a> {
    pub policy: &'a Policy,
    pub out: Vec<Mismatch>,
    pub stats: Stats,
}

impl<'a> Cmp<'a> {
    pub fn new(policy: &'a Policy) -> Self {
        Cmp { policy, out: vec![], stats: Stats::default() }
    }
    fn push(&mut self, path: &str, cause: &str, detail: String, index: Option<usize>) {
        self.out.push(Mismatch { path: path.to_string(), cause: cause.to_string(), detail, index });
    }

    /// Compare one float pair. Returns Err(cause) on mismatch.
    fn float_ok(&mut self, e: f64, a: f64, d: DType, scale: f64) -> Result<(), &'static str> {
        if e.is_nan() || a.is_nan() {
            return if e.is_nan() && a.is_nan() {
                Ok(())
            } else if e.is_nan() {
                Err(if a == 0.0 { "nan_swallowed" } else { "nan_mismatch" })
            } else {
                Err("nan_introduced")
            };
        }
        if e.is_infinite() || a.is_infinite() {
            return if e == a { Ok(()) } else { Err("inf_mismatch") };
        }
        if e == 0.0 && a == 0.0 {
            if self.policy.strict_zero_sign && e.is_sign_negative() != a.is_sign_negative() {
                return Err("zero_sign");
            }
            return Ok(());
        }
        self.stats.floats_compared += 1;
        let t = self.policy.tol(d);
        let diff = (e - a).abs();
        let rel = diff / e.abs().max(f64::MIN_POSITIVE);
        let ulp = ulp_dist(e, a, d);
        self.stats.max_abs_err = self.stats.max_abs_err.max(diff);
        if e != 0.0 {
            self.stats.max_rel_err = self.stats.max_rel_err.max(rel);
        }
        self.stats.max_ulp = self.stats.max_ulp.max(ulp);
        if diff <= t.atol + t.rtol * scale || ulp <= t.ulp {
            return Ok(());
        }
        if e.signum() != a.signum() && diff > 2.0 * e.abs().min(a.abs()) && e.abs() > t.atol {
            return Err("sign_flip");
        }
        let allowed = t.atol + t.rtol * scale;
        if diff <= 100.0 * allowed {
            Err("small_float_drift")
        } else {
            Err("large_error")
        }
    }

    pub fn compare(&mut self, e: &J, a: &J, path: &str) {
        // tensors
        if let Some(te) = as_tensor(e) {
            match (te, as_tensor(a)) {
                (Ok(te), Some(Ok(ta))) => self.tensor(&te, &ta, path),
                (Err(m), _) => self.push(path, "bad_expected_tensor", m, None),
                (_, Some(Err(m))) => self.push(path, "bad_tensor", m, None),
                (_, None) => self.push(path, "type", format!("expected tensor, got {}", kind(a)), None),
            }
            return;
        }
        // errors
        if let Some(et) = e.get("$error") {
            match a.get("$error") {
                Some(at) if at == et => {
                    if self.policy.messages && e.get("message") != a.get("message") {
                        self.push(path, "error_message", format!("expected {:?}, got {:?}", e.get("message"), a.get("message")), None);
                    }
                }
                Some(at) => self.push(path, "error_type", format!("expected {et}, got {at}"), None),
                None => self.push(path, "missing_error", format!("expected exception {et}, got a value"), None),
            }
            return;
        }
        if a.get("$error").is_some() {
            self.push(path, "unexpected_error", format!("got exception {}", a["$error"]), None);
            return;
        }
        // floats incl. special markers
        let ef = scalar_float(e).or_else(|| if e.is_f64() { e.as_f64() } else { None });
        let af = scalar_float(a).or_else(|| if a.is_f64() { a.as_f64() } else { None });
        if let (Some(x), Some(y)) = (ef, af) {
            let d = self.policy.json_dtype();
            if let Err(c) = self.float_ok(x, y, d, x.abs()) {
                self.push(path, c, format!("expected {x:e}, got {y:e} (|diff| {:e})", (x - y).abs()), None);
            }
            return;
        }
        match (e, a) {
            (J::Number(x), J::Number(y)) => {
                if x.is_f64() != y.is_f64() {
                    self.push(path, "int_vs_float", format!("expected {x}, got {y}"), None);
                } else if x != y {
                    self.push(path, "int_mismatch", format!("expected {x}, got {y}"), None);
                }
            }
            (J::Object(x), J::Object(y)) => {
                for (k, xv) in x {
                    match y.get(k) {
                        Some(yv) => self.compare(xv, yv, &format!("{path}.{k}")),
                        None => self.push(&format!("{path}.{k}"), "missing_key", "key missing in candidate output".into(), None),
                    }
                }
                for k in y.keys().filter(|k| !x.contains_key(*k)) {
                    self.push(&format!("{path}.{k}"), "extra_key", "key only in candidate output".into(), None);
                }
            }
            (J::Array(x), J::Array(y)) => {
                if x.len() != y.len() {
                    self.push(path, "length", format!("expected {} items, got {}", x.len(), y.len()), None);
                }
                for (i, (xv, yv)) in x.iter().zip(y).enumerate() {
                    self.compare(xv, yv, &format!("{path}[{i}]"));
                }
            }
            _ => {
                if kind(e) != kind(a) {
                    self.push(path, "type", format!("expected {}, got {}", kind(e), kind(a)), None);
                } else if e != a {
                    self.push(path, "value", format!("expected {}, got {}", crate::util::clip(&e.to_string(), 80), crate::util::clip(&a.to_string(), 80)), None);
                }
            }
        }
    }

    fn tensor(&mut self, e: &Tensor, a: &Tensor, path: &str) {
        if e.dtype != a.dtype {
            self.push(path, "dtype", format!("expected {}, got {}", e.dtype.name(), a.dtype.name()), None);
            return;
        }
        if e.shape != a.shape {
            self.push(path, "shape", format!("expected {:?}, got {:?}", e.shape, a.shape), None);
            return;
        }
        match (&e.data, &a.data) {
            (Data::I(x), Data::I(y)) => {
                let bad: Vec<usize> = (0..x.len()).filter(|&i| x[i] != y[i]).collect();
                if let Some(&i) = bad.first() {
                    self.push(path, "int_mismatch", format!("{} of {} elements differ; first at {i}: expected {}, got {}", bad.len(), x.len(), x[i], y[i]), Some(i));
                }
            }
            (Data::F(x), Data::F(y)) => {
                let peak = if self.policy.peak_relative { x.iter().filter(|v| v.is_finite()).fold(0.0f64, |m, v| m.max(v.abs())) } else { 0.0 };
                let mut first: Option<(usize, &'static str)> = None;
                let mut nbad = 0usize;
                let mut causes: BTreeMap<&'static str, usize> = BTreeMap::new();
                let mut worst = 0.0f64;
                for i in 0..x.len() {
                    let scale = if self.policy.peak_relative { peak } else { x[i].abs() };
                    if let Err(c) = self.float_ok(x[i], y[i], e.dtype, scale) {
                        nbad += 1;
                        *causes.entry(c).or_default() += 1;
                        if x[i].is_finite() && y[i].is_finite() {
                            worst = worst.max((x[i] - y[i]).abs());
                        }
                        if first.is_none() {
                            first = Some((i, c));
                        }
                    }
                }
                if let Some((i, _)) = first {
                    // most severe cause wins the label
                    let order = ["nan_swallowed", "nan_mismatch", "nan_introduced", "inf_mismatch", "sign_flip", "large_error", "zero_sign", "small_float_drift"];
                    let cause = order.iter().find(|c| causes.contains_key(*c)).copied().unwrap_or("value");
                    let t = self.policy.tol(e.dtype);
                    self.push(
                        path,
                        cause,
                        format!(
                            "{nbad} of {} {} elements out of tolerance (atol {} rtol {} ulp {}{}); first at {i}: expected {:e}, got {:e}; max |diff| {worst:e}",
                            x.len(),
                            e.dtype.name(),
                            t.atol,
                            t.rtol,
                            t.ulp,
                            if self.policy.peak_relative { ", peak-relative" } else { "" },
                            x[i],
                            y[i]
                        ),
                        Some(i),
                    );
                }
            }
            _ => self.push(path, "dtype", "float/int storage mismatch".into(), None),
        }
    }
}

fn kind(v: &J) -> &'static str {
    match v {
        J::Null => "null",
        J::Bool(_) => "bool",
        J::Number(n) if n.is_f64() => "float",
        J::Number(_) => "int",
        J::String(_) => "string",
        J::Array(_) => "list",
        J::Object(o) if o.contains_key("$tuple") => "tuple",
        J::Object(o) if o.contains_key("$tensor") => "tensor",
        J::Object(_) => "dict",
    }
}

/// Explanation for each cause label (shown by diff).
pub fn cause_hint(c: &str) -> &'static str {
    match c {
        "small_float_drift" => "within 100x of tolerance: FMA contraction, reduction order, TF32/fast-math, or a different summation tree. Fix the order or ask the user for a wider tolerance — never widen it yourself",
        "large_error" => "real numeric bug (wrong formula, wrong index, uninitialised memory, missing term)",
        "nan_swallowed" => "expected NaN but got 0: a nan_to_num / clamp / `x != x` guard that the original does not have",
        "nan_mismatch" | "nan_introduced" => "NaN positions differ: division by zero, log(0), or uninitialised values",
        "inf_mismatch" => "overflow behaviour differs (saturating vs IEEE inf)",
        "sign_flip" => "sign error",
        "zero_sign" => "-0.0 vs 0.0 (only checked with strict_zero_sign)",
        "dtype" => "output dtype changed (e.g. f64 accumulation leaked into the result, or bf16 instead of f32)",
        "shape" => "output shape changed (off-by-one, dropped batch dim, broadcasting)",
        "int_mismatch" => "integers/indices/masks must match exactly",
        "int_vs_float" => "3 vs 3.0: the original returns a different numeric type",
        "missing_error" => "the original raises here; the candidate swallowed the exception",
        "unexpected_error" => "candidate raised where the original returned a value",
        "error_type" => "different exception type",
        "length" => "different number of items",
        "missing_key" | "extra_key" => "output structure changed",
        _ => "",
    }
}

/// Encode a whole JSON tree's floats (f64) into tensor form helper: used by the demo/selftest.
pub fn tensor_f(dtype: DType, shape: Vec<usize>, v: Vec<f64>) -> J {
    Tensor { dtype, shape, data: Data::F(v) }.to_json()
}

pub fn obj(pairs: Vec<(&str, J)>) -> J {
    let mut m = Map::new();
    for (k, v) in pairs {
        m.insert(k.to_string(), v);
    }
    J::Object(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cmp(e: &J, a: &J, p: &Policy) -> Vec<Mismatch> {
        let mut c = Cmp::new(p);
        c.compare(e, a, "$");
        c.out
    }
    #[test]
    fn half_roundtrip() {
        for x in [0.0f32, 1.0, -2.5, 65504.0, 6.1035156e-5, 5.96e-8, 0.333] {
            let h = f32_to_f16(x);
            assert!((f16_to_f32(h) - x).abs() <= x.abs() * 1e-3 + 1e-7, "{x}");
            let b = f32_to_bf16(x);
            assert!((bf16_to_f32(b) - x).abs() <= x.abs() * 1e-2 + 1e-30, "{x}");
        }
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        assert_eq!(f16_to_f32(f32_to_f16(1e6)), f32::INFINITY);
    }
    #[test]
    fn dtype_defaults() {
        let p = Policy::default();
        let e = tensor_f(DType::F32, vec![2], vec![1.0, 2.0]);
        let ok = tensor_f(DType::F32, vec![2], vec![1.0 + 5e-7, 2.0]);
        let bad = tensor_f(DType::F32, vec![2], vec![1.001, 2.0]);
        assert!(cmp(&e, &ok, &p).is_empty());
        let m = cmp(&e, &bad, &p);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].cause, "large_error");
        // bf16 tolerates 1e-2
        let eb = tensor_f(DType::BF16, vec![1], vec![1.0]);
        let ab = tensor_f(DType::BF16, vec![1], vec![1.0078125]);
        assert!(cmp(&eb, &ab, &p).is_empty());
        // f64 is strict
        assert!(!cmp(&json!(1.0), &json!(1.0 + 1e-9), &p).is_empty());
        assert!(cmp(&json!(1.0), &json!(1.0 + 1e-15), &p).is_empty());
    }
    #[test]
    fn nan_and_ints() {
        let p = Policy::default();
        let e = tensor_f(DType::F32, vec![2], vec![f64::NAN, 1.0]);
        let a = tensor_f(DType::F32, vec![2], vec![0.0, 1.0]);
        assert_eq!(cmp(&e, &a, &p)[0].cause, "nan_swallowed");
        assert!(cmp(&e, &e, &p).is_empty());
        assert_eq!(cmp(&json!(3), &json!(3.0), &p)[0].cause, "int_vs_float");
        assert_eq!(cmp(&json!(3), &json!(4), &p)[0].cause, "int_mismatch");
        let f64t = tensor_f(DType::F64, vec![2], vec![f64::NAN, 1.0]);
        assert_eq!(cmp(&e, &f64t, &p)[0].cause, "dtype");
        let short = tensor_f(DType::F32, vec![1], vec![1.0]);
        assert_eq!(cmp(&e, &short, &p)[0].cause, "shape");
    }
    #[test]
    fn peak_relative() {
        let mut p = Policy::default();
        let e = tensor_f(DType::F32, vec![2], vec![1000.0, 1e-4]);
        let a = tensor_f(DType::F32, vec![2], vec![1000.0, 1.1e-4]);
        assert!(!cmp(&e, &a, &p).is_empty());
        p.peak_relative = true;
        assert!(cmp(&e, &a, &p).is_empty());
    }
    #[test]
    fn large_tolerance_needs_permission() {
        let mut p = Policy::default();
        p.per_dtype.insert("f32".into(), Tol { atol: 1e-2, rtol: 1e-2, ulp: 4 });
        assert!(p.validate().is_err());
        p.allow_large_tolerance = true;
        assert!(p.validate().is_ok());
        assert!(!p.loosened().is_empty());
    }
    #[test]
    fn errors() {
        let p = Policy::default();
        assert_eq!(cmp(&json!({"$error": "ValueError"}), &json!(0), &p)[0].cause, "missing_error");
        assert!(cmp(&json!({"$error": "ValueError", "message": "a"}), &json!({"$error": "ValueError", "message": "b"}), &p).is_empty());
    }
}
