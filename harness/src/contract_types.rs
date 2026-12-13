use crate::util::Res;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(untagged)]
pub enum Dim {
    N(i64),
    E(String),
}

impl From<i64> for Dim {
    fn from(n: i64) -> Dim {
        Dim::N(n)
    }
}
impl From<&str> for Dim {
    fn from(s: &str) -> Dim {
        Dim::E(s.into())
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    F64,
    F32,
    F16,
    Bf16,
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
    pub fn bytes(self) -> usize {
        match self {
            DType::F64 | DType::I64 | DType::U64 => 8,
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::F16 | DType::Bf16 | DType::I16 | DType::U16 => 2,
            DType::I8 | DType::U8 | DType::Bool => 1,
        }
    }
        pub fn name(self) -> &'static str {
        match self {
            DType::F64 => "f64",
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::Bf16 => "bf16",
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
        matches!(self, DType::F64 | DType::F32 | DType::F16 | DType::Bf16)
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
        #[default]
    RowMajor,
        Soa,
        ColMajor,
        Opaque,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Lifetime {
    Persistent,
        Iteration,
        Step,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Buffer {
    pub name: String,
        pub shape: Vec<Dim>,
    pub dtype: DType,
    #[serde(default)]
    pub layout: Layout,
        pub owner_module: String,
        #[serde(default)]
    pub readers: Vec<String>,
    pub lifetime: Lifetime,
        #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truth: Option<String>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
    pub init: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub units: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handoff: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mutated_by: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct Resources {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smem_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regs_per_thread: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<u32>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Unknown {
    pub name: String,
    pub decides: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_at: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum LaunchKind {
        #[default]
    Kernel,
        Library,
        Copy,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Launch {
    #[serde(default)]
    pub kind: LaunchKind,
        pub over: Vec<Dim>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block: Option<u32>,
        #[serde(default = "yes")]
    pub captured: bool,
}

fn yes() -> bool {
    true
}
fn main_stream() -> String {
    "main".into()
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Bound {
    Memory,
    Compute,
    Latency,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Kernel {
        pub name: String,
    pub module: String,
        pub slot: String,
    #[serde(default = "main_stream")]
    pub stream: String,
    #[serde(default)]
    pub reads: Vec<String>,
    #[serde(default)]
    pub writes: Vec<String>,
    pub launch: Launch,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rng: Vec<String>,
            #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub phases: Vec<String>,
    #[serde(default, rename = "loop", skip_serializing_if = "Option::is_none")]
    pub loop_dim: Option<Dim>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flops: Option<Dim>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<Dim>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<Bound>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resources: Option<Resources>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Event {
    pub after: String,
    pub before: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum FlagClass {
        #[default]
    Perf,
        Numerics,
        Algorithm,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Flag {
    pub name: String,
    pub module: String,
        pub technique_ids: Vec<String>,
    #[serde(default)]
    pub class: FlagClass,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct L1Case {
    pub name: String,
    pub module: String,
    pub run: Vec<String>,
        #[serde(default)]
    pub index: i64,
            #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rng_calls: BTreeMap<String, u32>,
    pub inputs: BTreeMap<String, String>,
    pub expect: BTreeMap<String, String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ModuleDecl {
        pub dir: String,
        pub owns_files: Vec<String>,
            #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slots: Vec<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Repeat {
    pub repeat: Dim,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub body: Vec<Step>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(untagged)]
pub enum Step {
    Kernel(String),
    Repeat(Repeat),
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct Contract {
    pub dims: BTreeMap<String, Dim>,
    pub buffers: Vec<Buffer>,
    pub kernels: Vec<Kernel>,
            #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub setup: Vec<String>,
        pub order: Vec<Step>,
    #[serde(default)]
    pub events: Vec<Event>,
    #[serde(default)]
    pub flags: Vec<Flag>,
    #[serde(default)]
    pub l1_cases: Vec<L1Case>,
        pub modules: BTreeMap<String, ModuleDecl>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unknowns: Vec<Unknown>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_export_bytes_per_step: Option<u64>,
}

impl Contract {
    pub fn parse(text: &str) -> Res<Contract> {
        serde_yaml::from_str(text).map_err(|e| format!("contract: {e}"))
    }
    pub fn load(path: &Path) -> Res<Contract> {
        let t = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_yaml::from_str(&t).map_err(|e| format!("{}: {e}", path.display()))
    }
    pub fn to_yaml(&self) -> Res<String> {
        serde_yaml::to_string(self).map_err(|e| e.to_string())
    }
    pub fn save(&self, path: &Path) -> Res {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        std::fs::write(path, self.to_yaml()?).map_err(|e| format!("{}: {e}", path.display()))
    }
    pub fn buffer(&self, name: &str) -> Option<&Buffer> {
        self.buffers.iter().find(|b| b.name == name)
    }
    pub fn kernel(&self, name: &str) -> Option<&Kernel> {
        self.kernels.iter().find(|k| k.name == name)
    }
        pub fn eval(&self, d: &Dim) -> Res<f64> {
        self.eval_depth(d, 0)
    }
    fn eval_depth(&self, d: &Dim, depth: usize) -> Res<f64> {
        if depth > 32 {
            return Err("dims: cyclic definition".into());
        }
        match d {
            Dim::N(n) => Ok(*n as f64),
            Dim::E(s) => {
                let toks = tokenize(s);
                let mut i = 0;
                let v = self.expr(&toks, &mut i, depth)?;
                if i != toks.len() {
                    return Err(format!("dims: trailing tokens in `{s}`"));
                }
                Ok(v)
            }
        }
    }
    fn expr(&self, t: &[String], i: &mut usize, dp: usize) -> Res<f64> {
        let mut v = self.term(t, i, dp)?;
        while *i < t.len() && (t[*i] == "+" || t[*i] == "-") {
            let op = t[*i].clone();
            *i += 1;
            let r = self.term(t, i, dp)?;
            v = if op == "+" { v + r } else { v - r };
        }
        Ok(v)
    }
    fn term(&self, t: &[String], i: &mut usize, dp: usize) -> Res<f64> {
        let mut v = self.atom(t, i, dp)?;
        while *i < t.len() && (t[*i] == "*" || t[*i] == "/") {
            let op = t[*i].clone();
            *i += 1;
            let r = self.atom(t, i, dp)?;
            v = if op == "*" { v * r } else { v / r };
        }
        Ok(v)
    }
    fn atom(&self, t: &[String], i: &mut usize, dp: usize) -> Res<f64> {
        let tok = t.get(*i).ok_or("dims: unexpected end")?.clone();
        *i += 1;
        if tok == "(" {
            let v = self.expr(t, i, dp)?;
            if t.get(*i).map(String::as_str) != Some(")") {
                return Err("dims: missing )".into());
            }
            *i += 1;
            return Ok(v);
        }
        if let Ok(x) = tok.parse::<f64>() {
            return Ok(x);
        }
        let d = self.dims.get(&tok).ok_or(format!("dims: unknown dim `{tok}`"))?;
        self.eval_depth(d, dp + 1)
    }
        pub fn numel(&self, b: &Buffer) -> Res<u64> {
        let mut n = 1.0;
        for s in &b.shape {
            n *= self.eval(s)?;
        }
        Ok(n as u64)
    }
}

fn tokenize(e: &str) -> Vec<String> {
    let mut v = vec![];
    let mut cur = String::new();
    for ch in e.chars() {
        if "+-*/()".contains(ch) {
            if !cur.trim().is_empty() {
                v.push(cur.trim().to_string());
            }
            cur.clear();
            v.push(ch.to_string());
        } else if !ch.is_whitespace() {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        v.push(cur);
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dims_and_order_parse() {
        let c = Contract::parse(
            r#"
dims: {n_env: 8, t_len: 128, batch: "n_env*t_len"}
buffers:
  - {name: x, shape: [n_env, 4], dtype: f32, layout: soa, owner_module: sim, lifetime: persistent}
kernels:
  - {name: k, module: sim, slot: integrator, reads: [x], writes: [x], launch: {over: [n_env]}}
order:
  - {repeat: t_len, body: [k]}
  - k
modules: {sim: {dir: sim, owns_files: ["sim/**"]}}
"#,
        )
        .unwrap();
        assert_eq!(c.eval(&Dim::from("batch")).unwrap(), 1024.0);
        assert_eq!(c.eval(&Dim::from("(n_env+t_len)/8")).unwrap(), 17.0);
        assert_eq!(c.numel(&c.buffers[0]).unwrap(), 32);
        assert!(matches!(&c.order[0], Step::Repeat(r) if r.body == vec![Step::Kernel("k".into())]));
        assert_eq!(c.kernels[0].stream, "main");
        assert!(c.kernels[0].launch.captured);
        assert!(Contract::parse("dims: {}\nbuffers: []\nkernels: []\norder: []\nmodules: {}\nbogus: 1\n").is_err());
    }
}
