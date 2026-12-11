//! Minimal safetensors reader (no external crates).
use std::collections::BTreeMap;

pub struct Tensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl Tensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    /// Values as f64 (F64 F32 F16 BF16 I64 I32 I16 I8 U8 BOOL U16 U32 U64).
    pub fn f64s(&self) -> Vec<f64> {
        let d = &self.data;
        let n = self.numel();
        let at = |i: usize, w: usize| &d[i * w..i * w + w];
        (0..n)
            .map(|i| match self.dtype.as_str() {
                "F64" => f64::from_le_bytes(at(i, 8).try_into().unwrap()),
                "F32" => f32::from_le_bytes(at(i, 4).try_into().unwrap()) as f64,
                "F16" => f16_to_f64(u16::from_le_bytes(at(i, 2).try_into().unwrap())),
                "BF16" => f32::from_bits((u16::from_le_bytes(at(i, 2).try_into().unwrap()) as u32) << 16) as f64,
                "I64" => i64::from_le_bytes(at(i, 8).try_into().unwrap()) as f64,
                "I32" => i32::from_le_bytes(at(i, 4).try_into().unwrap()) as f64,
                "I16" => i16::from_le_bytes(at(i, 2).try_into().unwrap()) as f64,
                "I8" => d[i] as i8 as f64,
                "U8" | "BOOL" => d[i] as f64,
                "U16" => u16::from_le_bytes(at(i, 2).try_into().unwrap()) as f64,
                "U32" => u32::from_le_bytes(at(i, 4).try_into().unwrap()) as f64,
                "U64" => u64::from_le_bytes(at(i, 8).try_into().unwrap()) as f64,
                t => panic!("safetensors dtype {t} not supported"),
            })
            .collect()
    }
}

pub fn f16_to_f64(h: u16) -> f64 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f64;
    s * match e {
        0 => m * 2f64.powi(-24),
        31 => {
            if m == 0.0 {
                f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => (1.0 + m / 1024.0) * 2f64.powi(e - 15),
    }
}

pub struct File {
    pub tensors: BTreeMap<String, Tensor>,
    pub meta: BTreeMap<String, String>,
}

/// Parse a safetensors file. Header values are read with a tiny JSON scanner (strings, ints, arrays).
pub fn load(path: &std::path::Path) -> Result<File, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() < 8 {
        return Err(format!("{}: too short", path.display()));
    }
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let hdr = std::str::from_utf8(&b[8..8 + n]).map_err(|e| e.to_string())?;
    let body = &b[8 + n..];
    let v = Json::parse(hdr)?;
    let mut tensors = BTreeMap::new();
    let mut meta = BTreeMap::new();
    if let Json::Obj(o) = v {
        for (k, v) in o {
            if k == "__metadata__" {
                if let Json::Obj(m) = v {
                    for (mk, mv) in m {
                        if let Json::Str(s) = mv {
                            meta.insert(mk, s);
                        }
                    }
                }
                continue;
            }
            let get = |f: &str| match &v {
                Json::Obj(o) => o.iter().find(|(k, _)| k == f).map(|(_, v)| v.clone()),
                _ => None,
            };
            let dtype = match get("dtype") {
                Some(Json::Str(s)) => s,
                _ => return Err(format!("{k}: no dtype")),
            };
            let nums = |j: Option<Json>| -> Vec<usize> {
                match j {
                    Some(Json::Arr(a)) => a.into_iter().filter_map(|x| if let Json::Num(n) = x { Some(n as usize) } else { None }).collect(),
                    _ => vec![],
                }
            };
            let shape = nums(get("shape"));
            let off = nums(get("data_offsets"));
            if off.len() != 2 || off[1] > body.len() {
                return Err(format!("{k}: bad data_offsets"));
            }
            tensors.insert(k, Tensor { dtype, shape, data: body[off[0]..off[1]].to_vec() });
        }
    }
    Ok(File { tensors, meta })
}

#[derive(Clone, Debug)]
enum Json {
    Obj(Vec<(String, Json)>),
    Arr(Vec<Json>),
    Str(String),
    Num(f64),
    Other,
}

impl Json {
    fn parse(s: &str) -> Result<Json, String> {
        let c: Vec<char> = s.chars().collect();
        let mut i = 0;
        Self::val(&c, &mut i)
    }
    fn ws(c: &[char], i: &mut usize) {
        while *i < c.len() && c[*i].is_whitespace() {
            *i += 1;
        }
    }
    fn val(c: &[char], i: &mut usize) -> Result<Json, String> {
        Self::ws(c, i);
        match c.get(*i) {
            Some('{') => {
                *i += 1;
                let mut o = vec![];
                loop {
                    Self::ws(c, i);
                    if c.get(*i) == Some(&'}') {
                        *i += 1;
                        return Ok(Json::Obj(o));
                    }
                    let k = match Self::val(c, i)? {
                        Json::Str(s) => s,
                        _ => return Err("json: key".into()),
                    };
                    Self::ws(c, i);
                    *i += 1; // :
                    let v = Self::val(c, i)?;
                    o.push((k, v));
                    Self::ws(c, i);
                    if c.get(*i) == Some(&',') {
                        *i += 1;
                    }
                }
            }
            Some('[') => {
                *i += 1;
                let mut a = vec![];
                loop {
                    Self::ws(c, i);
                    if c.get(*i) == Some(&']') {
                        *i += 1;
                        return Ok(Json::Arr(a));
                    }
                    a.push(Self::val(c, i)?);
                    Self::ws(c, i);
                    if c.get(*i) == Some(&',') {
                        *i += 1;
                    }
                }
            }
            Some('"') => {
                *i += 1;
                let mut s = String::new();
                while *i < c.len() && c[*i] != '"' {
                    if c[*i] == '\\' {
                        *i += 1;
                        match c.get(*i) {
                            Some('n') => s.push('\n'),
                            Some('t') => s.push('\t'),
                            Some('u') => {
                                let h: String = c[*i + 1..*i + 5].iter().collect();
                                s.push(char::from_u32(u32::from_str_radix(&h, 16).unwrap_or(63)).unwrap_or('?'));
                                *i += 4;
                            }
                            Some(x) => s.push(*x),
                            None => {}
                        }
                    } else {
                        s.push(c[*i]);
                    }
                    *i += 1;
                }
                *i += 1;
                Ok(Json::Str(s))
            }
            Some(_) => {
                let st = *i;
                while *i < c.len() && !",}] \n\r\t".contains(c[*i]) {
                    *i += 1;
                }
                let t: String = c[st..*i].iter().collect();
                Ok(t.parse::<f64>().map(Json::Num).unwrap_or(Json::Other))
            }
            None => Err("json: unexpected end".into()),
        }
    }
}
