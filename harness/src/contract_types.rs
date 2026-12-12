//! `native/contract.yaml` — the design contract every module agent builds against (T0, frozen).
//!
//! Load/save plus dim evaluation only; the checks are `contract_check.rs` (D1), the generated Rust
//! structs are `native_new.rs` (D2). Field names shared with `tools/fta-prof/src/contract.rs`
//! (`dims`, `buffers[].{name,shape,dtype}`, `kernels[].{name,reads,writes,flops,bytes}`) keep the
//! same meaning there: fta-prof computes per-kernel bytes from `reads`+`writes` buffer sizes
//! unless `bytes` overrides it, and FLOPs from `flops`. Unknown fields are rejected (typos fail).
//! Format reference: `skills/training-fast-anything/contract.md`.
use crate::util::Res;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// A size: an integer or an expression over `dims` (`+ - * /`, parentheses), e.g. `n_env*t_len`.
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
    /// Name as written in YAML and in safetensors headers' lower-case form (`f32`, `bf16`, ...).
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

/// Physical layout of a buffer whose `shape` is the logical shape.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    /// last dim contiguous (C order)
    #[default]
    RowMajor,
    /// first dim contiguous (structure of arrays: `[n_env, 4]` is stored as 4 arrays of `n_env`)
    Soa,
    /// first dim contiguous for 2-D matrices (BLAS column-major)
    ColMajor,
    /// packed blob whose internal layout the owner module documents (e.g. flat parameters)
    Opaque,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Lifetime {
    /// lives across training iterations (params, optimizer state, env state); readable any time
    Persistent,
    /// written and consumed inside one training iteration (rollout storage, advantages)
    Iteration,
    /// written and consumed inside one env step / one minibatch step
    Step,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Buffer {
    pub name: String,
    /// logical shape
    pub shape: Vec<Dim>,
    pub dtype: DType,
    #[serde(default)]
    pub layout: Layout,
    /// the one module that allocates it and defines its layout (others may write it if listed as a kernel write)
    pub owner_module: String,
    /// modules that read it (besides the owner)
    #[serde(default)]
    pub readers: Vec<String>,
    pub lifetime: Lifetime,
    /// spec.yaml tensor name this buffer must match in verification (`verify_out` uses the same name)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truth: Option<String>,
    /// persistent buffers with no recorded tensor: the value every element holds at the start
    /// (e.g. episode counters 0, iteration counter 1); L2 stages it like a truth tensor
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub init: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum LaunchKind {
    /// our CUDA kernel
    #[default]
    Kernel,
    /// a vendor library call (cuBLASLt, CUB)
    Library,
    /// an async copy (e.g. device -> pinned host for logging)
    Copy,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Launch {
    #[serde(default)]
    pub kind: LaunchKind,
    /// logical index space the launch parallelizes over, e.g. `[n_env]` or `[mb, hidden]`
    pub over: Vec<Dim>,
    /// threads per block when the design fixes it (else the module decides)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block: Option<u32>,
    /// part of the captured per-iteration CUDA Graph (default true)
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
    /// also the substring fta-prof matches against measured (demangled) kernel names
    pub name: String,
    pub module: String,
    /// slot kind (`ontology/cards/vocab.yaml` `slot_kinds`): integrator, contact, elementwise,
    /// reduction, mlp, scan, optimizer, loss, reset, observe, io. The generator puts that
    /// kind's technique menu at the top of the kernel file.
    pub slot: String,
    #[serde(default = "main_stream")]
    pub stream: String,
    #[serde(default)]
    pub reads: Vec<String>,
    #[serde(default)]
    pub writes: Vec<String>,
    pub launch: Launch,
    /// spec.yaml RNG sites this kernel draws from (injected in verify mode)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rng: Vec<String>,
    /// fta-core parts the kernel is built from (vocab `parts`: `tile`, `reduce`, `philox`,
    /// `fused_mlp`, ...); the generator puts their API and technique menu next to the empty body
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<String>,
    /// FLOPs per launch (number or dims expression); absent = 0
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flops: Option<Dim>,
    /// bytes per launch override (default: size of reads + writes)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<Dim>,
    /// expected roofline bound (fta-prof SOL table)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<Bound>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc: Option<String>,
}

/// Cross-stream dependency: `before` (on its stream) waits on an event recorded after `after`.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Event {
    pub after: String,
    pub before: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum FlagClass {
    /// changes speed only; results identical within dtype tolerance
    #[default]
    Perf,
    /// changes numerics (lower precision, approximations, non-deterministic reduction order)
    Numerics,
    /// changes the algorithm's sample path (e.g. larger batch profile); judged by L4 only
    Algorithm,
}

/// An optimization that `FTA_OFF=<name>` turns off at run time.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Flag {
    pub name: String,
    pub module: String,
    /// ontology technique ids (ontology/index.json) this flag implements
    pub technique_ids: Vec<String>,
    #[serde(default)]
    pub class: FlagClass,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc: Option<String>,
}

/// One slot-level check: load `inputs` into buffers, run `run` kernels in order, compare `expect`.
///
/// Keys are `<buffer>` or `<buffer>[<i>]` (row i of the buffer's first dimension). Values are
/// truth tensor names without a file (`physics_step/in/state@0`): `tfa verify` reads them from
/// `truth/seed0.safetensors` for the visible case and from `heldout/seed<s>.safetensors` for the
/// held-out variants, so one case declaration serves every seed. Inputs are staged into
/// `verify_in/`; the native binary never sees `expect`.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct L1Case {
    pub name: String,
    pub module: String,
    pub run: Vec<String>,
    /// value of the enclosing `repeat` index the kernels run with (e.g. rollout step t)
    #[serde(default)]
    pub index: i64,
    /// rng site -> call number of its calling function whose recorded draws are injected
    /// (`rng/seed<s>.safetensors` tensor `<site>@<call>`); sites not listed use call 0
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rng_calls: BTreeMap<String, u32>,
    pub inputs: BTreeMap<String, String>,
    pub expect: BTreeMap<String, String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ModuleDecl {
    /// crate directory relative to native/
    pub dir: String,
    /// globs relative to native/ that only this module's agent edits
    pub owns_files: Vec<String>,
    /// kernel slots of this module (filled by the generator from `kernels[].module`); a module
    /// with no slots gets no worker
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slots: Vec<String>,
}

/// `{repeat: <dim>, name?: <label>, body: [...]}` inside `order`.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Repeat {
    pub repeat: Dim,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub body: Vec<Step>,
}

/// One entry of `order` (one training iteration): a kernel name or a repeated block.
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
    /// kernels launched once, eagerly, in this order before the first training step (parameter
    /// init, initial env reset); not captured. A kernel may also appear in `order`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub setup: Vec<String>,
    /// one training iteration, in launch order
    pub order: Vec<Step>,
    #[serde(default)]
    pub events: Vec<Event>,
    #[serde(default)]
    pub flags: Vec<Flag>,
    #[serde(default)]
    pub l1_cases: Vec<L1Case>,
    /// module name -> crate dir and owned files
    pub modules: BTreeMap<String, ModuleDecl>,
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
    /// Value of a dim (integer, or expression over `dims`; same grammar as fta-prof).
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
    /// Element count of a buffer.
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
