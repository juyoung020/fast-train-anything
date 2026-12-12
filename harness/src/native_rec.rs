//! `tfa baseline` for C/C++ references (entry = a native program, not python).
//!
//! The user's sources are built twice with `harness/native_rec/tfa_record.cmake` (a CMake toolchain
//! file: compiler flags + linking the runtime, no source edits):
//!   record build (-O0 -g -finstrument-functions, every draw of rand()/<random> engines routed
//!     through the runtime by a force-included header): every user function entry/exit calls the
//!     runtime with the function's frame (CFA). Boundary tensors are found from DWARF here:
//!     `this` members (`self.<member>`), reference/pointer parameters (`<param>.<member>`), arrays,
//!     std::vector of numbers. The plan file tells the runtime where each tensor lives.
//!   speed build (the user's optimisation, -g1, -fpatchable-function-entry=5,0): measured once by
//!     fta-prof; the runtime patches only the driver's entry to append one steps-file line per call.
//! Order: discover (call graph -> driver and step functions) -> record (truth, rng, spec) -> speed
//! (fta-prof, the one measurement) -> replays of the record build: recorded draws injected (must be
//! bit-identical), low precision (each call restarted from its recorded inputs rounded to f32/bf16),
//! held-out seeds (`--seed` replaced), horizon (1 f32 ulp perturbation), L3 statistics.
//!
//! What it cannot infer, it asks for in `.tfa/native.yaml` (all optional):
//!   source: <dir with CMakeLists.txt>    target: <cmake target>     cmake_args: [-DFOO=ON]
//!   driver: <qualified fn name>          step_fns: [<name or regex>]  n_env: 64
//!   counts: {"<fn>.<param>": n}  (element count of a raw pointer parameter)   build_type: Release
use crate::native_cli::{BaselineArgs, Env};
use crate::result_types::save;
use crate::spec_types::{Invariant, RngSite, Spec, StepFn, TensorSpec};
use crate::unit::Outcome;
use crate::util::{shell_split, which, Res};
use crate::verify::st;
use gimli::{AttributeValue, EndianSlice, LittleEndian, Reader, UnwindSection};
use object::{Object, ObjectSection, ObjectSymbol};
use serde::Deserialize;
use serde_json::{json, Value as J};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;

type R<'a> = EndianSlice<'a, LittleEndian>;

// =====================================================================================
// configuration
// =====================================================================================

#[derive(Deserialize, Default, Debug, Clone)]
#[serde(default)]
pub struct NativeCfg {
    pub source: Option<PathBuf>,
    pub target: Option<String>,
    pub cmake_args: Vec<String>,
    pub build_type: Option<String>,
    pub driver: Option<String>,
    pub step_fns: Vec<String>,
    pub n_env: Option<u64>,
    pub counts: BTreeMap<String, i64>,
    /// seconds of the discovery run (default 15)
    pub discover_s: Option<f64>,
    pub cxx: Option<String>,
    pub cc: Option<String>,
}

/// An entry is native unless it runs python (or a .py file).
pub fn is_native(entry: &[String]) -> bool {
    let Some(p) = entry.first() else { return false };
    let stem = Path::new(p).file_stem().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
    !(stem.starts_with("python") || stem == "py" || p.ends_with(".py") || stem == "uv" || stem == "conda")
}

// =====================================================================================
// DWARF analysis
// =====================================================================================

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Deref,
    Add(i64),
}

#[derive(Clone, Debug)]
pub struct Leaf {
    pub name: String,
    /// 1 in, 2 out, 3 both
    pub io: u8,
    pub writable: bool,
    pub dtype: &'static str,
    pub dims: Vec<i64>,
    /// A fixed array, V std::vector, S scalar
    pub term: char,
    pub root: i64,
    pub ops: Vec<Op>,
    /// term N: named-root adapter kind
    pub kind: &'static str,
}

#[derive(Clone, Debug, Default)]
pub struct FnInfo {
    pub rva: u64,
    pub name: String,
    pub linkage: String,
    pub where_: String,
    pub cfa_reg: u16,
    pub cfa_off: i64,
    pub leaves: Vec<Leaf>,
    pub ctor_dtor: bool,
    /// what could not be located (e.g. raw pointer without a count)
    pub needs: Vec<String>,
}

#[derive(Default, Debug)]
pub struct Binary {
    pub fns: Vec<FnInfo>,
    pub producers: Vec<String>,
    pub image_base: u64,
}

/// `gimli::DwTag` (0.32) has no `Default`; compares and matches like the tag it wraps.
#[derive(Clone, Copy, Debug)]
struct DwTagD(gimli::DwTag);
impl Default for DwTagD {
    fn default() -> Self {
        DwTagD(gimli::DwTag(0))
    }
}
impl PartialEq<gimli::DwTag> for DwTagD {
    fn eq(&self, o: &gimli::DwTag) -> bool {
        self.0 == *o
    }
}

#[derive(Clone, Debug, Default)]
struct Node {
    tag: DwTagD,
    parent: Option<usize>,
    children: Vec<usize>,
    name: Option<String>,
    linkage: Option<String>,
    ty: Option<usize>,
    spec: Option<usize>,
    origin: Option<usize>,
    low_pc: Option<u64>,
    frame_base: Option<Vec<u8>>,
    location: Option<Vec<u8>>,
    member_loc: Option<i64>,
    byte_size: Option<u64>,
    encoding: Option<u8>,
    count: Option<i64>,
    decl_file: Option<u64>,
    decl_line: Option<u64>,
    artificial: bool,
    declaration: bool,
    external: bool,
}

fn system_path(p: &str) -> bool {
    let l = p.replace('\\', "/").to_lowercase();
    ["include/c++", "/mingw64/", "/mingw32/", "x86_64-w64-mingw32", "/usr/include", "/usr/lib", "tfa_rng.h", "native_rec/"].iter().any(|s| l.contains(s))
}

fn sleb(b: &[u8], i: &mut usize) -> i64 {
    let (mut r, mut sh) = (0i64, 0);
    loop {
        let x = b[*i];
        *i += 1;
        r |= ((x & 0x7f) as i64) << sh;
        sh += 7;
        if x & 0x80 == 0 {
            if sh < 64 && x & 0x40 != 0 {
                r |= -1i64 << sh;
            }
            return r;
        }
    }
}

/// `DW_OP_fbreg off [DW_OP_deref]` -> (off, deref)
fn parse_fbreg(e: &[u8]) -> Option<(i64, bool)> {
    if e.first() != Some(&0x91) {
        return None;
    }
    let mut i = 1;
    let off = sleb(e, &mut i);
    match &e[i..] {
        [] => Some((off, false)),
        [0x06] => Some((off, true)),
        _ => None,
    }
}

struct UnitNodes {
    nodes: Vec<Node>,
    files: Vec<String>,
}

fn load_unit<'a>(dwarf: &gimli::Dwarf<R<'a>>, unit: &gimli::Unit<R<'a>>) -> Res<UnitNodes> {
    let mut nodes: Vec<Node> = vec![];
    let mut by_off: HashMap<usize, usize> = HashMap::new();
    let mut refs: Vec<(usize, u8, usize)> = vec![]; // (node, which: 0 ty 1 spec 2 origin, unit offset)
    let ge = |e: gimli::Error| e.to_string();
    let mut cur = unit.entries();
    let mut stack: Vec<usize> = vec![];
    let mut depth: isize = 0;
    while let Some((delta, e)) = cur.next_dfs().map_err(ge)? {
        depth += delta;
        while stack.len() as isize > depth {
            stack.pop();
        }
        let mut n = Node { tag: DwTagD(e.tag()), parent: stack.last().copied(), ..Default::default() };
        let idx = nodes.len();
        let mut attrs = e.attrs();
        while let Some(a) = attrs.next().map_err(ge)? {
            let v = a.value();
            match a.name() {
                gimli::DW_AT_name => n.name = dwarf.attr_string(unit, v).ok().map(|s| s.to_string_lossy().into_owned()),
                gimli::DW_AT_linkage_name | gimli::DW_AT_MIPS_linkage_name => {
                    n.linkage = dwarf.attr_string(unit, v).ok().map(|s| s.to_string_lossy().into_owned())
                }
                gimli::DW_AT_type | gimli::DW_AT_specification | gimli::DW_AT_abstract_origin => {
                    let which = match a.name() { gimli::DW_AT_type => 0, gimli::DW_AT_specification => 1, _ => 2 };
                    let off = match v {
                        AttributeValue::UnitRef(o) => Some(o.0),
                        AttributeValue::DebugInfoRef(o) => o.to_unit_offset(&unit.header).map(|u| u.0),
                        _ => None,
                    };
                    if let Some(o) = off {
                        refs.push((idx, which, o));
                    }
                }
                gimli::DW_AT_low_pc => n.low_pc = dwarf.attr_address(unit, v).ok().flatten(),
                gimli::DW_AT_frame_base => {
                    if let AttributeValue::Exprloc(x) = v {
                        n.frame_base = Some(x.0.to_slice().map(|c| c.into_owned()).unwrap_or_default());
                    }
                }
                gimli::DW_AT_location => {
                    if let AttributeValue::Exprloc(x) = v {
                        n.location = Some(x.0.to_slice().map(|c| c.into_owned()).unwrap_or_default());
                    }
                }
                gimli::DW_AT_data_member_location => n.member_loc = v.sdata_value().or(v.udata_value().map(|u| u as i64)),
                gimli::DW_AT_byte_size => n.byte_size = v.udata_value(),
                gimli::DW_AT_encoding => {
                    if let AttributeValue::Encoding(en) = v {
                        n.encoding = Some(en.0)
                    }
                }
                gimli::DW_AT_count => n.count = v.sdata_value().or(v.udata_value().map(|u| u as i64)),
                gimli::DW_AT_upper_bound => n.count = v.sdata_value().or(v.udata_value().map(|u| u as i64)).map(|u| u + 1),
                gimli::DW_AT_decl_file => n.decl_file = match v { AttributeValue::FileIndex(i) => Some(i), _ => v.udata_value() },
                gimli::DW_AT_decl_line => n.decl_line = v.udata_value(),
                gimli::DW_AT_artificial => n.artificial = matches!(v, AttributeValue::Flag(true)),
                gimli::DW_AT_declaration => n.declaration = matches!(v, AttributeValue::Flag(true)),
                gimli::DW_AT_external => n.external = matches!(v, AttributeValue::Flag(true)),
                _ => {}
            }
        }
        by_off.insert(e.offset().0, idx);
        if let Some(p) = n.parent {
            nodes[p].children.push(idx);
        }
        nodes.push(n);
        stack.push(idx);
    }
    for (idx, which, o) in refs {
        if let Some(&t) = by_off.get(&o) {
            match which {
                0 => nodes[idx].ty = Some(t),
                1 => nodes[idx].spec = Some(t),
                _ => nodes[idx].origin = Some(t),
            }
        }
    }
    let mut files = vec![];
    if let Some(lp) = &unit.line_program {
        let h = lp.header();
        let n = h.file_names().len();
        let base = if h.version() >= 5 { 0 } else { 1 };
        if base == 1 {
            files.push(String::new());
        }
        for i in base..n as u64 + base {
            let s = h.file(i).map(|f| {
                let mut p = String::new();
                if let Some(d) = f.directory(h) {
                    if let Ok(d) = dwarf.attr_string(unit, d) {
                        p = d.to_string_lossy().into_owned();
                    }
                }
                let name = dwarf.attr_string(unit, f.path_name()).ok().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                if Path::new(&name).is_absolute() || p.is_empty() { name } else { format!("{p}/{name}") }
            });
            files.push(s.unwrap_or_default());
        }
    }
    Ok(UnitNodes { nodes, files })
}

struct TypeWalk<'u> {
    u: &'u UnitNodes,
    leaves: Vec<Leaf>,
    max_leaves: usize,
}

const ARITH_STD: &[&str] = &["std", "__gnu_cxx", "__cxx11"];

impl<'u> TypeWalk<'u> {
    fn strip(&self, mut t: usize, konst: &mut bool) -> usize {
        for _ in 0..32 {
            let n = &self.u.nodes[t];
            match n.tag.0 {
                gimli::DW_TAG_typedef | gimli::DW_TAG_volatile_type | gimli::DW_TAG_restrict_type | gimli::DW_TAG_atomic_type => {}
                gimli::DW_TAG_const_type => *konst = true,
                _ => return t,
            }
            match n.ty {
                Some(x) => t = x,
                None => return t,
            }
        }
        t
    }
    fn arith(&self, t: usize) -> Option<&'static str> {
        let n = &self.u.nodes[t];
        let sz = n.byte_size.unwrap_or(0);
        match n.tag.0 {
            gimli::DW_TAG_base_type => match (n.encoding?, sz) {
                (4, 8) => Some("f64"),
                (4, 4) => Some("f32"),
                (2, 1) => Some("bool"),
                (5 | 6, 8) => Some("i64"),
                (5 | 6, 4) => Some("i32"),
                (5 | 6, 2) => Some("i16"),
                (5 | 6, 1) => Some("i8"),
                (7 | 8, 8) => Some("u64"),
                (7 | 8, 4) => Some("u32"),
                (7 | 8, 2) => Some("u16"),
                (7 | 8, 1) => Some("u8"),
                (0x10, 4) => Some("u32"), // UTF char
                _ => None,
            },
            gimli::DW_TAG_enumeration_type => match sz {
                8 => Some("i64"),
                2 => Some("i16"),
                1 => Some("i8"),
                _ => Some("i32"),
            },
            _ => None,
        }
    }
    fn in_std(&self, t: usize) -> bool {
        let mut p = self.u.nodes[t].parent;
        while let Some(i) = p {
            let n = &self.u.nodes[i];
            if n.tag == gimli::DW_TAG_namespace && n.name.as_deref().is_some_and(|s| ARITH_STD.contains(&s)) {
                return true;
            }
            p = n.parent;
        }
        false
    }
    fn template_arg(&self, t: usize) -> Option<usize> {
        self.u.nodes[t].children.iter().find(|&&c| self.u.nodes[c].tag == gimli::DW_TAG_template_type_parameter).and_then(|&c| self.u.nodes[c].ty)
    }
    fn push(&mut self, l: Leaf) {
        if self.leaves.len() < self.max_leaves {
            self.leaves.push(l);
        }
    }
    /// leaves of an object of type `t` located at `root` + `ops`
    fn walk(&mut self, t: usize, name: &str, root: i64, ops: &[Op], io: u8, writable: bool, depth: u32) {
        if depth > 8 || self.leaves.len() >= self.max_leaves {
            return;
        }
        let mut konst = false;
        let t = self.strip(t, &mut konst);
        let (io, writable) = if konst { (io & 1, false) } else { (io, writable) };
        if let Some(dt) = self.arith(t) {
            self.push(Leaf { name: name.into(), io, writable, dtype: dt, dims: vec![], term: 'S', root, ops: ops.to_vec(), kind: "" });
            return;
        }
        let n = self.u.nodes[t].clone();
        match n.tag.0 {
            gimli::DW_TAG_array_type => {
                let dims: Vec<i64> = n.children.iter().filter(|&&c| self.u.nodes[c].tag == gimli::DW_TAG_subrange_type).map(|&c| self.u.nodes[c].count.unwrap_or(0)).collect();
                if dims.is_empty() || dims.iter().any(|&d| d <= 0) {
                    return;
                }
                let Some(et) = n.ty else { return };
                let mut k2 = false;
                let et = self.strip(et, &mut k2);
                if let Some(dt) = self.arith(et) {
                    self.push(Leaf { name: name.into(), io, writable: writable && !k2, dtype: dt, dims, term: 'A', root, ops: ops.to_vec(), kind: "" });
                } else if matches!(self.u.nodes[et].tag.0, gimli::DW_TAG_structure_type | gimli::DW_TAG_class_type) {
                    let total: i64 = dims.iter().product();
                    let esz = self.u.nodes[et].byte_size.unwrap_or(0) as i64;
                    if total <= 16 && esz > 0 {
                        for i in 0..total {
                            let mut o = ops.to_vec();
                            o.push(Op::Add(i * esz));
                            self.walk(et, &format!("{name}[{i}]"), root, &o, io, writable && !k2, depth + 1);
                        }
                    }
                }
            }
            gimli::DW_TAG_structure_type | gimli::DW_TAG_class_type => {
                if n.declaration {
                    return;
                }
                let tn = n.name.clone().unwrap_or_default();
                if self.in_std(t) {
                    if tn.starts_with("vector<") {
                        if let Some(et) = self.template_arg(t) {
                            let mut k2 = false;
                            let et = self.strip(et, &mut k2);
                            if let Some(dt) = self.arith(et) {
                                if dt != "bool" || self.u.nodes[et].byte_size == Some(1) && !tn.starts_with("vector<bool") {
                                    self.push(Leaf { name: name.into(), io, writable, dtype: dt, dims: vec![0], term: 'V', root, ops: ops.to_vec(), kind: "" });
                                }
                            }
                        }
                        return;
                    }
                    if !(tn.starts_with("array<") || tn.starts_with("pair<") || tn.starts_with("complex<")) {
                        return; // other library types (strings, maps, engines, distributions, ...)
                    }
                }
                for &c in &n.children {
                    let m = self.u.nodes[c].clone();
                    let Some(off) = m.member_loc else { continue };
                    let Some(mt) = m.ty else { continue };
                    let mut o = ops.to_vec();
                    if off != 0 {
                        o.push(Op::Add(off));
                    }
                    match m.tag.0 {
                        gimli::DW_TAG_inheritance => self.walk(mt, name, root, &o, io, writable, depth + 1),
                        gimli::DW_TAG_member => {
                            let mn = m.name.clone().unwrap_or_default();
                            if mn.starts_with("_vptr") || m.artificial || mn.is_empty() {
                                continue;
                            }
                            let child = if mn == "_M_elems" { name.to_string() } else { format!("{name}.{mn}") };
                            self.walk(mt, &child, root, &o, io, writable, depth + 1);
                        }
                        _ => {}
                    }
                }
            }
            _ => {} // pointers, references, unions, functions: not followed
        }
    }
}

/// Classes whose state is read by name (adapter in harness/native_rec, linked into the record build):
/// JSBSim::FGFDMExec -> every numeric node of its property tree (`tfa_roots_jsbsim.cpp`).
pub fn named_root_kind(class: &str) -> Option<&'static str> {
    match class {
        "JSBSim::FGFDMExec" => Some("jsbsim"),
        _ => None,
    }
}

fn qualify(nodes: &[Node], i: usize) -> String {
    let mut parts = vec![nodes[i].name.clone().unwrap_or_default()];
    let mut p = nodes[i].parent;
    while let Some(j) = p {
        let n = &nodes[j];
        if matches!(n.tag.0, gimli::DW_TAG_namespace | gimli::DW_TAG_class_type | gimli::DW_TAG_structure_type | gimli::DW_TAG_union_type) {
            parts.push(n.name.clone().unwrap_or_else(|| "(anonymous)".into()));
        }
        p = n.parent;
    }
    parts.reverse();
    parts.join("::")
}

/// CFA rule (register, offset) of the function body: the row of the function's FDE that covers the
/// most bytes (at -O0 that is everything after the prologue, where the hook is called).
fn cfa_rules(file: &object::File) -> HashMap<u64, (u16, i64)> {
    let mut out = HashMap::new();
    let Some(sec) = file.section_by_name(".debug_frame") else { return out };
    let Ok(data) = sec.data() else { return out };
    let mut df = gimli::DebugFrame::new(data, LittleEndian);
    df.set_address_size(8);
    let bases = gimli::BaseAddresses::default();
    let mut ctx = Box::new(gimli::UnwindContext::new());
    let mut entries = df.entries(&bases);
    while let Ok(Some(e)) = entries.next() {
        let gimli::CieOrFde::Fde(partial) = e else { continue };
        let Ok(fde) = partial.parse(gimli::DebugFrame::cie_from_offset) else { continue };
        let Ok(mut rows) = fde.rows(&df, &bases, &mut ctx) else { continue };
        let mut best: Option<(u64, u16, i64)> = None;
        while let Ok(Some(row)) = rows.next_row() {
            if let gimli::CfaRule::RegisterAndOffset { register, offset } = row.cfa() {
                let len = row.end_address() - row.start_address();
                if best.is_none_or(|b| len > b.0) {
                    best = Some((len, register.0, *offset));
                }
            }
        }
        if let Some((_, r, o)) = best {
            out.insert(fde.initial_address(), (r, o));
        }
    }
    out
}

/// Read every user function of a record-build binary: name, frame rule, boundary leaves.
pub fn analyze(exe: &Path, counts: &BTreeMap<String, i64>, with_leaves: bool) -> Res<Binary> {
    let data = std::fs::read(exe).map_err(|e| format!("{}: {e}", exe.display()))?;
    let file = object::File::parse(&*data).map_err(|e| format!("{}: {e}", exe.display()))?;
    let image_base = file.relative_address_base();
    let load = |id: gimli::SectionId| -> Result<R, gimli::Error> {
        Ok(EndianSlice::new(file.section_by_name(id.name()).and_then(|s| s.data().ok()).unwrap_or(&[]), LittleEndian))
    };
    let dwarf = gimli::Dwarf::load(load).map_err(|e| e.to_string())?;
    let cfa = if with_leaves { cfa_rules(&file) } else { HashMap::new() };
    let mut bin = Binary { image_base, ..Default::default() };
    let mut units = dwarf.units();
    let mut seen: BTreeSet<u64> = BTreeSet::new();
    while let Some(h) = units.next().map_err(|e| e.to_string())? {
        let unit = dwarf.unit(h).map_err(|e| e.to_string())?;
        if let Ok(mut c) = unit.entries_tree(None) {
            if let Ok(root) = c.root() {
                if let Ok(Some(v)) = root.entry().attr_value(gimli::DW_AT_producer) {
                    if let Ok(s) = dwarf.attr_string(&unit, v) {
                        bin.producers.push(s.to_string_lossy().into_owned());
                    }
                }
            }
        }
        let un = load_unit(&dwarf, &unit)?;
        for (i, n) in un.nodes.iter().enumerate() {
            if n.tag != gimli::DW_TAG_subprogram || n.declaration {
                continue;
            }
            let Some(pc) = n.low_pc.filter(|&p| p != 0) else { continue };
            if !seen.insert(pc) {
                continue;
            }
            // declaration DIE (class member or abstract origin) carries name, scope, file
            let mut decl = i;
            for _ in 0..4 {
                match un.nodes[decl].spec.or(un.nodes[decl].origin) {
                    Some(d) => decl = d,
                    None => break,
                }
            }
            let dn = &un.nodes[decl];
            let file_name = dn.decl_file.or(n.decl_file).and_then(|f| un.files.get(f as usize).cloned()).unwrap_or_default();
            if file_name.is_empty() || system_path(&file_name) {
                continue;
            }
            let short = dn.name.clone().unwrap_or_default();
            if short.is_empty() {
                continue;
            }
            let name = qualify(&un.nodes, decl);
            let class = dn.parent.and_then(|p| un.nodes[p].name.clone()).unwrap_or_default();
            let class_base = class.split('<').next().unwrap_or("").to_string();
            let ctor_dtor = short.starts_with('~') || (!class_base.is_empty() && short.split('<').next() == Some(class_base.as_str()));
            let where_ = format!("{}:{}", Path::new(&file_name).file_name().and_then(|s| s.to_str()).unwrap_or(&file_name), dn.decl_line.or(n.decl_line).unwrap_or(0));
            let mut f = FnInfo {
                rva: pc - image_base,
                name,
                linkage: n.linkage.clone().or(dn.linkage.clone()).unwrap_or_default(),
                where_,
                ctor_dtor,
                ..Default::default()
            };
            if with_leaves {
                match n.frame_base.as_deref() {
                    Some([0x9c]) => match cfa.get(&pc) {
                        Some(&(r, o)) => {
                            f.cfa_reg = r;
                            f.cfa_off = o;
                        }
                        None => f.needs.push("no .debug_frame row for the function (CFA unknown)".into()),
                    },
                    Some(e) if !e.is_empty() && (e[0] == 0x76 || e[0] == 0x77) => {
                        let mut j = 1;
                        f.cfa_reg = if e[0] == 0x76 { 6 } else { 7 };
                        f.cfa_off = sleb(e, &mut j);
                    }
                    _ => f.needs.push("frame base is not DW_OP_call_frame_cfa / breg (record build not -O0?)".into()),
                }
                if f.needs.is_empty() {
                    let mut w = TypeWalk { u: &un, leaves: vec![], max_leaves: 400 };
                    for &c in &n.children {
                        let p = &un.nodes[c];
                        if p.tag != gimli::DW_TAG_formal_parameter {
                            continue;
                        }
                        let po = p.origin.map(|o| &un.nodes[o]);
                        let pname = p.name.clone().or(po.and_then(|o| o.name.clone())).unwrap_or_else(|| format!("arg{}", w.leaves.len()));
                        let Some(pt) = p.ty.or(po.and_then(|o| o.ty)) else { continue };
                        let artificial = p.artificial || po.is_some_and(|o| o.artificial);
                        let Some((off, deref)) = p.location.as_deref().and_then(parse_fbreg) else {
                            f.needs.push(format!("{pname}: location not a frame slot"));
                            continue;
                        };
                        let mut ops = vec![];
                        if deref {
                            ops.push(Op::Deref);
                        }
                        let mut k = false;
                        let st = w.strip(pt, &mut k);
                        let sn = &un.nodes[st];
                        let label = if artificial && pname == "this" { "self".to_string() } else { pname.clone() };
                        match sn.tag.0 {
                            gimli::DW_TAG_pointer_type | gimli::DW_TAG_reference_type | gimli::DW_TAG_rvalue_reference_type => {
                                let Some(inner) = sn.ty else { continue };
                                let mut kc = false;
                                let it = w.strip(inner, &mut kc);
                                let (io, wr) = if kc { (1u8, false) } else { (3u8, true) };
                                ops.push(Op::Deref);
                                // named roots: objects whose state is read by name through an adapter
                                // (its members are not walked: paths, file times and caches are not simulation state)
                                if let Some(kind) = named_root_kind(&qualify(&un.nodes, it)) {
                                    w.push(Leaf { name: format!("{label}.props"), io: 3, writable: false, dtype: "f64", dims: vec![], term: 'N', root: off, ops: ops.clone(), kind });
                                } else if let Some(dt) = w.arith(it) {
                                    if sn.tag == gimli::DW_TAG_pointer_type {
                                        let key = format!("{}.{}", f.name, pname);
                                        match counts.get(&key) {
                                            Some(&cnt) => w.push(Leaf { name: label, io, writable: wr, dtype: dt, dims: vec![cnt], term: 'A', root: off, ops, kind: "" }),
                                            None => f.needs.push(format!("counts: {{\"{key}\": <elements>}}  (raw {dt} pointer parameter)")),
                                        }
                                    } else {
                                        w.push(Leaf { name: label, io, writable: wr, dtype: dt, dims: vec![], term: 'S', root: off, ops, kind: "" });
                                    }
                                } else {
                                    w.walk(it, &label, off, &ops, io, wr, 0);
                                }
                            }
                            _ => w.walk(pt, &label, off, &ops, 1, false, 0),
                        }
                    }
                    f.leaves = w.leaves;
                }
            }
            bin.fns.push(f);
        }
    }
    // overloaded / duplicate names get #2, #3 in address order
    let mut cnt: HashMap<String, usize> = HashMap::new();
    bin.fns.sort_by_key(|f| f.rva);
    for f in bin.fns.iter_mut() {
        let c = cnt.entry(f.name.clone()).or_insert(0);
        *c += 1;
        if *c > 1 {
            f.name = format!("{}#{}", f.name, c);
        }
    }
    Ok(bin)
}

/// Symbol RVA by mangled name (speed build).
pub fn symbol_rva(exe: &Path, linkage: &str, name: &str) -> Res<u64> {
    let data = std::fs::read(exe).map_err(|e| format!("{}: {e}", exe.display()))?;
    let file = object::File::parse(&*data).map_err(|e| e.to_string())?;
    let base = file.relative_address_base();
    for s in file.symbols() {
        if let Ok(n) = s.name() {
            if !linkage.is_empty() && n == linkage {
                return Ok(s.address() - base);
            }
        }
    }
    // fall back to DWARF names (-g1)
    let b = analyze(exe, &BTreeMap::new(), false)?;
    b.fns.iter().find(|f| f.name == name || (!linkage.is_empty() && f.linkage == linkage)).map(|f| f.rva)
        .ok_or(format!("driver {name} ({linkage}) not found in the speed build {} (inlined there?)", exe.display()))
}

// =====================================================================================
// plan / runtime io
// =====================================================================================

pub fn write_plan(path: &Path, bin: &Binary, rec: &BTreeSet<usize>, driver: Option<usize>, perturb: Option<usize>) -> Res {
    let mut s = String::from("TFA_PLAN 1\n");
    for (i, f) in bin.fns.iter().enumerate() {
        let r = rec.contains(&i);
        s += &format!("F {:x} {} {} {} {}\n", f.rva, f.cfa_reg, f.cfa_off, r as u8, f.name);
        if r {
            for l in &f.leaves {
                let ops: Vec<String> = l.ops.iter().map(|o| match o { Op::Deref => "D".into(), Op::Add(n) => n.to_string() }).collect();
                let dims: Vec<String> = l.dims.iter().map(|d| d.to_string()).collect();
                s += &format!("L {} {} {} {} {} {} {} {} {} {}\n", l.io, l.writable as u8, l.dtype, l.dims.len(), dims.join(" "), l.term, l.root, ops.len(), ops.join(" "),
                    if l.kind.is_empty() { l.name.clone() } else { format!("{}|{}", l.name, l.kind) });
            }
        }
    }
    if let Some(d) = driver {
        s += &format!("D {:x}\n", bin.fns[d].rva);
    }
    if let Some(p) = perturb {
        s += &format!("P {:x}\n", bin.fns[p].rva);
    }
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    std::fs::write(path, s).map_err(|e| format!("{}: {e}", path.display()))
}

fn hex(v: &J) -> u64 {
    v.as_str().and_then(|s| u64::from_str_radix(s, 16).ok()).unwrap_or(0)
}

// =====================================================================================
// toolchain and builds
// =====================================================================================

pub struct Toolchain {
    pub cxx: PathBuf,
    pub cc: PathBuf,
    pub cmake: PathBuf,
    pub ninja: Option<PathBuf>,
    pub specs: Option<PathBuf>,
}

fn rec_dir(env: &Env) -> PathBuf {
    if let Ok(r) = env.plugin_root() {
        let d = r.join("harness").join("native_rec");
        if d.join("tfa_rec.cpp").exists() {
            return d;
        }
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("native_rec")
}

fn fwd(p: &Path) -> String {
    p.display().to_string().replace('\\', "/")
}

fn run_cmd(c: &mut Command, what: &str) -> Res<String> {
    let o = c.output().map_err(|e| format!("{what}: {e}"))?;
    let out = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    if !o.status.success() {
        // compiler/linker errors first (a parallel build's tail is mostly other jobs' progress lines)
        let errs: Vec<&str> = out.lines().filter(|l| l.contains("error") || l.contains("FAILED") || l.contains("undefined reference")).take(12).collect();
        let tail: Vec<&str> = out.lines().rev().take(12).collect();
        return Err(format!("{what} failed:\n{}\n...\n{}", errs.join("\n"), tail.into_iter().rev().collect::<Vec<_>>().join("\n")));
    }
    Ok(out)
}

pub fn toolchain(cfg: &NativeCfg, work: &Path) -> Res<Toolchain> {
    let find = |explicit: &Option<String>, env_var: &str, name: &str| -> Option<PathBuf> {
        explicit.clone().map(PathBuf::from).or_else(|| std::env::var_os(env_var).map(PathBuf::from)).or_else(|| which(name))
    };
    let cxx = find(&cfg.cxx, "TFA_REC_CXX", "g++").ok_or("no C++ compiler: put g++ (GCC >= 9, x86-64) on PATH or set cxx: in .tfa/native.yaml")?;
    let cc = find(&cfg.cc, "TFA_REC_CC", "gcc").unwrap_or_else(|| cxx.clone());
    let cmake = which("cmake").ok_or("cmake not on PATH")?;
    let ninja = which("ninja");
    // MinGW gcc cannot find default-manifest.o when its install path has a space: a specs file
    // without it (the manifest only embeds a default application manifest)
    let mut specs = None;
    if cfg!(windows) && cxx.display().to_string().contains(' ') {
        let o = Command::new(&cxx).arg("-dumpspecs").output().map_err(|e| e.to_string())?;
        let t = String::from_utf8_lossy(&o.stdout);
        let mut lines = t.lines();
        while let Some(l) = lines.next() {
            if l.trim() == "*endfile:" {
                if let Some(body) = lines.next() {
                    if body.contains("default-manifest") {
                        let fixed = body.replace("%{!shared:%:if-exists(default-manifest.o%s)}", "");
                        let p = work.join("rt").join("tfa_nomanifest.specs");
                        std::fs::create_dir_all(p.parent().unwrap()).map_err(|e| e.to_string())?;
                        std::fs::write(&p, format!("*endfile:\n{fixed}\n\n")).map_err(|e| e.to_string())?;
                        specs = Some(p);
                    }
                }
                break;
            }
        }
    }
    Ok(Toolchain { cxx, cc, cmake, ninja, specs })
}

pub fn build_runtime(tc: &Toolchain, src: &Path, work: &Path) -> Res<Vec<PathBuf>> {
    let rt = work.join("rt");
    std::fs::create_dir_all(&rt).map_err(|e| e.to_string())?;
    let a = rt.join("tfa_rec.o");
    let b = rt.join("tfa_rec_stubs.o");
    run_cmd(Command::new(&tc.cxx).args(["-std=c++17", "-O2", "-c"]).arg(src.join("tfa_rec.cpp")).arg("-o").arg(&a), "compile tfa_rec.cpp")?;
    run_cmd(Command::new(&tc.cxx).arg("-c").arg(src.join("tfa_rec_stubs.S")).arg("-o").arg(&b), "assemble tfa_rec_stubs.S")?;
    Ok(vec![a, b])
}

fn find_exe(dir: &Path, target: &str, depth: u32) -> Option<PathBuf> {
    let want = [format!("{target}.exe"), target.to_string()];
    let rd = std::fs::read_dir(dir).ok()?;
    let mut subdirs = vec![];
    for e in rd.flatten() {
        let p = e.path();
        if p.is_file() && want.iter().any(|w| p.file_name().and_then(|s| s.to_str()) == Some(w.as_str())) {
            return Some(p);
        }
        if p.is_dir() && depth > 0 && !p.file_name().is_some_and(|n| n == "CMakeFiles") {
            subdirs.push(p);
        }
    }
    subdirs.iter().find_map(|d| find_exe(d, target, depth - 1))
}

/// Configure and build one mode; returns the target executable.
pub fn cmake_build(tc: &Toolchain, src: &Path, build: &Path, mode: &str, target: &str, rt: &[PathBuf], recdir: &Path, cfg: &NativeCfg) -> Res<PathBuf> {
    let mut c = Command::new(&tc.cmake);
    c.arg("-S").arg(src).arg("-B").arg(build);
    if tc.ninja.is_some() {
        c.args(["-G", "Ninja"]);
    }
    let bt = if mode == "record" { "TfaRecord".to_string() } else { cfg.build_type.clone().unwrap_or_else(|| "Release".into()) };
    c.arg(format!("-DCMAKE_TOOLCHAIN_FILE={}", fwd(&recdir.join("tfa_record.cmake"))))
        .arg(format!("-DTFA_REC_MODE={mode}"))
        .arg(format!("-DTFA_REC_DIR={}", fwd(recdir)))
        .arg(format!("-DTFA_REC_RT_OBJS={}", rt.iter().map(|p| fwd(p)).collect::<Vec<_>>().join(";")))
        .arg(format!("-DTFA_REC_CXX={}", fwd(&tc.cxx)))
        .arg(format!("-DTFA_REC_CC={}", fwd(&tc.cc)))
        .arg(format!("-DCMAKE_BUILD_TYPE={bt}"));
    if let Some(s) = &tc.specs {
        c.arg(format!("-DTFA_REC_SPECS={}", fwd(s)));
    }
    c.args(&cfg.cmake_args);
    run_cmd(&mut c, &format!("cmake configure ({mode})"))?;
    // the runtime objects are link inputs CMake does not track: relink every time
    if let Some(old) = find_exe(build, target, 4) {
        let _ = std::fs::remove_file(old);
    }
    let jobs = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).to_string();
    run_cmd(Command::new(&tc.cmake).arg("--build").arg(build).args(["--target", target, "-j", &jobs]), &format!("cmake build ({mode}, target {target})"))?;
    find_exe(build, target, 4).ok_or(format!("built target {target}, but no executable named {target} under {}", build.display()))
}

// =====================================================================================
// runs of the record build
// =====================================================================================

pub fn replace_seed(args: &[String], s: u64) -> Option<Vec<String>> {
    let mut out = args.to_vec();
    for i in 0..out.len() {
        if out[i] == "--seed" && i + 1 < out.len() {
            out[i + 1] = s.to_string();
            return Some(out);
        }
        if let Some(rest) = out[i].strip_prefix("--seed=") {
            let _ = rest;
            out[i] = format!("--seed={s}");
            return Some(out);
        }
    }
    None
}

pub fn entry_seed(args: &[String]) -> u64 {
    for i in 0..args.len() {
        if args[i] == "--seed" && i + 1 < args.len() {
            return args[i + 1].parse().unwrap_or(0);
        }
        if let Some(v) = args[i].strip_prefix("--seed=") {
            return v.parse().unwrap_or(0);
        }
    }
    0
}

pub struct RunOut {
    pub meta: J,
    pub stderr: String,
}

pub fn run_rec(exe: &Path, args: &[String], cwd: &Path, envs: &[(&str, String)]) -> Res<RunOut> {
    let meta = envs.iter().find(|(k, _)| *k == "TFA_REC_META").map(|(_, v)| PathBuf::from(v));
    if let Some(m) = &meta {
        let _ = std::fs::remove_file(m);
    }
    let mut c = Command::new(exe);
    c.args(args).current_dir(cwd);
    for (k, v) in envs {
        c.env(k, v);
    }
    let o = c.output().map_err(|e| format!("{}: {e}", exe.display()))?;
    let stderr = String::from_utf8_lossy(&o.stderr).to_string();
    let meta_j = match &meta {
        Some(m) => match std::fs::read_to_string(m) {
            Ok(t) => serde_json::from_str(&t).map_err(|e| format!("{}: {e}", m.display()))?,
            Err(_) => {
                return Err(format!("{} exited ({}) without writing {}; stderr: {}", exe.display(), o.status, m.display(),
                    stderr.lines().rev().take(8).collect::<Vec<_>>().join(" | ")))
            }
        },
        None => J::Null,
    };
    Ok(RunOut { meta: meta_j, stderr })
}

// =====================================================================================
// driver and step-function selection
// =====================================================================================

pub struct Selection {
    pub driver: usize,
    pub steps: Vec<usize>,
    /// fn index -> calls per driver call
    pub per_driver: HashMap<usize, f64>,
    pub why: String,
}

pub fn select(bin: &Binary, meta: &J, cfg: &NativeCfg) -> Res<Selection> {
    let by_rva: HashMap<u64, usize> = bin.fns.iter().enumerate().map(|(i, f)| (f.rva, i)).collect();
    let mut calls: HashMap<usize, u64> = HashMap::new();
    for f in meta["fns"].as_array().into_iter().flatten() {
        if let Some(&i) = by_rva.get(&hex(&f["rva"])) {
            calls.insert(i, f["calls"].as_u64().unwrap_or(0));
        }
    }
    let mut children: HashMap<Option<usize>, BTreeMap<usize, u64>> = HashMap::new();
    for e in meta["edges"].as_array().into_iter().flatten() {
        let p = hex(&e[0]);
        let p = if p == 0 { None } else { by_rva.get(&p).copied() };
        if let Some(&c) = by_rva.get(&hex(&e[1])) {
            *children.entry(p).or_default().entry(c).or_insert(0) += e[2].as_u64().unwrap_or(0);
        }
    }
    let has_out = |i: usize| bin.fns[i].leaves.iter().any(|l| l.io & 2 != 0) && !bin.fns[i].ctor_dtor;
    // depth from the roots (BFS)
    let mut depth: HashMap<usize, u32> = HashMap::new();
    let mut q: std::collections::VecDeque<(usize, u32)> = children.get(&None).map(|m| m.keys().map(|&c| (c, 0)).collect()).unwrap_or_default();
    while let Some((i, d)) = q.pop_front() {
        if depth.contains_key(&i) {
            continue;
        }
        depth.insert(i, d);
        if let Some(m) = children.get(&Some(i)) {
            for &c in m.keys() {
                q.push_back((c, d + 1));
            }
        }
    }
    let find_name = |pat: &str| -> Option<usize> {
        bin.fns.iter().position(|f| f.name == pat).or_else(|| {
            let re = regex::Regex::new(&format!("^(?:{pat})$")).ok()?;
            bin.fns.iter().position(|f| re.is_match(&f.name))
        })
    };
    // does a function (transitively, 3 levels) reach a function with output leaves?
    fn reaches(i: usize, ch: &HashMap<Option<usize>, BTreeMap<usize, u64>>, has: &dyn Fn(usize) -> bool, d: u32) -> bool {
        if has(i) {
            return true;
        }
        d > 0 && ch.get(&Some(i)).is_some_and(|m| m.keys().any(|&c| reaches(c, ch, has, d - 1)))
    }
    let (driver, why) = match &cfg.driver {
        Some(d) => (find_name(d).ok_or(format!(".tfa/native.yaml driver: {d} is not a function of the record build"))?, "native.yaml driver".to_string()),
        None => {
            let mut cand: Vec<usize> = calls.iter().filter(|(&i, &c)| c >= 3 && depth.contains_key(&i)
                && children.get(&Some(i)).is_some_and(|m| m.keys().any(|&c| reaches(c, &children, &has_out, 3)))).map(|(&i, _)| i).collect();
            cand.sort_by_key(|&i| (depth[&i], std::cmp::Reverse(children.get(&Some(i)).map(|m| m.len()).unwrap_or(0)), bin.fns[i].rva));
            let Some(&d) = cand.first() else {
                return Err("no training-step function found: no user function is called >= 3 times and calls functions with array state. \
                            Set `driver: <function>` in .tfa/native.yaml (and record longer: the discovery run lasts discover_s seconds)".into());
            };
            (d, format!("shallowest repeated function above stateful calls (depth {}, {} calls)", depth[&d], calls[&d]))
        }
    };
    let dcalls = calls.get(&driver).copied().unwrap_or(1).max(1) as f64;
    let mut steps: Vec<usize> = vec![];
    if !cfg.step_fns.is_empty() {
        for p in &cfg.step_fns {
            let re = regex::Regex::new(&format!("^(?:{p})$")).map_err(|e| format!("step_fns {p}: {e}"))?;
            steps.extend(bin.fns.iter().enumerate().filter(|(i, f)| re.is_match(&f.name) && calls.contains_key(i)).map(|(i, _)| i));
        }
    } else {
        // direct callees of the driver with output state; wrappers without state are looked through;
        // a callee that itself calls >= 3 stateful functions also contributes those (one level)
        let mut todo: Vec<(usize, u32)> = children.get(&Some(driver)).map(|m| m.keys().map(|&c| (c, 0)).collect()).unwrap_or_default();
        let mut seen = BTreeSet::new();
        while let Some((c, lvl)) = todo.pop() {
            if !seen.insert(c) || c == driver {
                continue;
            }
            let kids: Vec<usize> = children.get(&Some(c)).map(|m| m.keys().copied().filter(|&k| has_out(k)).collect()).unwrap_or_default();
            if has_out(c) {
                steps.push(c);
                // a named root (e.g. a JSBSim FGFDMExec's property tree) already holds its callees' state
                let named = bin.fns[c].leaves.iter().any(|l| l.term == 'N');
                if kids.len() >= 3 && lvl < 2 && !named {
                    todo.extend(kids.iter().map(|&k| (k, lvl + 1)));
                }
            } else if lvl < 3 {
                todo.extend(children.get(&Some(c)).map(|m| m.keys().map(|&k| (k, lvl + 1)).collect::<Vec<_>>()).unwrap_or_default());
            }
        }
    }
    steps.dedup();
    // per class with a named root, one function is enough (the most frequent, e.g. FGFDMExec::Run over its
    // Get/SetPropertyValue accessors): the root already holds the whole object's state
    {
        let cls = |i: usize| bin.fns[i].name.rsplit_once("::").map(|x| x.0.to_string()).unwrap_or_default();
        let named: Vec<usize> = steps.iter().copied().filter(|&i| bin.fns[i].leaves.iter().any(|l| l.term == 'N')).collect();
        let mut best: HashMap<String, usize> = HashMap::new();
        for &i in &named {
            let c = calls.get(&i).copied().unwrap_or(0);
            let e = best.entry(cls(i)).or_insert(i);
            if c > calls.get(e).copied().unwrap_or(0) {
                *e = i;
            }
        }
        steps.retain(|i| !named.contains(i) || best.values().any(|b| b == i));
    }
    steps.sort_by_key(|&i| {
        let ord = meta["order"].as_array().and_then(|o| o.iter().position(|x| hex(x) == bin.fns[i].rva)).unwrap_or(usize::MAX);
        (ord, bin.fns[i].rva)
    });
    steps.dedup();
    if steps.is_empty() {
        return Err(format!("driver {} calls no function with recordable output state (this members, reference/pointer parameters of numbers, \
                            arrays, std::vector). Name them with `step_fns:` in .tfa/native.yaml", bin.fns[driver].name));
    }
    // calls per driver call, from calls made after the driver started (pre-driver calls excluded)
    let mut per = HashMap::new();
    for f in meta["fns"].as_array().into_iter().flatten() {
        if let Some(&i) = by_rva.get(&hex(&f["rva"])) {
            // `pre` (calls before the driver's first call) is only meaningful once a driver is known;
            // the discovery run has none (driver_calls 0) and counts everything as pre
            let pre = if meta["driver_calls"].as_u64().unwrap_or(0) > 0 { f["pre"].as_u64().unwrap_or(0) } else { 0 };
            let c = f["calls"].as_u64().unwrap_or(0).saturating_sub(pre);
            per.insert(i, c as f64 / dcalls);
        }
    }
    Ok(Selection { driver, steps, per_driver: per, why })
}

// =====================================================================================
// comparisons
// =====================================================================================

fn identical(a: &st::Tensors, b: &st::Tensors) -> (bool, usize, Option<J>) {
    let mut first = None;
    for (k, t) in a {
        match b.get(k) {
            None => {
                first.get_or_insert(json!({"name": k, "why": "missing in replay"}));
            }
            Some(u) if u.shape != t.shape || u.data != t.data => {
                first.get_or_insert(json!({"name": k, "why": "values differ"}));
            }
            _ => {}
        }
    }
    (first.is_none(), a.len(), first)
}

/// `<fn>/<io>/<leaf>@<call>` -> (`<fn>/<leaf>`) for named-root vectors (`*.props`)
fn root_key(name: &str) -> Option<String> {
    let base = name.rsplit_once('@').map(|x| x.0).unwrap_or(name);
    if !base.ends_with(".props") {
        return None;
    }
    for io in ["/in/", "/out/"] {
        if let Some((f, l)) = base.split_once(io) {
            return Some(format!("{f}/{l}"));
        }
    }
    None
}

/// Elements of named-root vectors that differ between two runs given the same draws.
fn nondeterministic(a: &st::Tensors, b: &st::Tensors) -> BTreeMap<String, BTreeSet<usize>> {
    let mut out: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    for (k, t) in a {
        let (Some(key), Some(u)) = (root_key(k), b.get(k)) else { continue };
        if u.shape != t.shape || u.data == t.data {
            continue;
        }
        for (i, (x, y)) in t.to_f64().iter().zip(u.to_f64()).enumerate() {
            if x.to_bits() != y.to_bits() && !(x.is_nan() && y.is_nan()) {
                out.entry(key.clone()).or_default().insert(i);
            }
        }
    }
    out
}

fn mask(ts: &mut st::Tensors, m: &BTreeMap<String, BTreeSet<usize>>) {
    if m.is_empty() {
        return;
    }
    for (k, t) in ts.iter_mut() {
        let Some(idx) = root_key(k).and_then(|key| m.get(&key)) else { continue };
        let mut v = t.to_f64();
        for &i in idx {
            if i < v.len() {
                v[i] = f64::NAN;
            }
        }
        *t = st::T::from_f64(t.dtype, t.shape.clone(), &v);
    }
}

fn call_of(name: &str) -> Option<(String, u64)> {
    let (n, c) = name.rsplit_once('@')?;
    Some((n.to_string(), c.parse().ok()?))
}

// =====================================================================================
// the command
// =====================================================================================

fn fail(what: &str, hint: &str, data: J) -> Outcome {
    Outcome::new("fail", json!({"error": what, "hint": hint, "detail": data}), format!("FAIL baseline (native) {what}\nhint: {hint}"))
}

fn hyper(args: &[String]) -> BTreeMap<String, serde_yaml::Value> {
    let mut h = BTreeMap::new();
    let mut i = 0;
    while i < args.len() {
        if let Some(k) = args[i].strip_prefix("--") {
            if let Some((k2, v)) = k.split_once('=') {
                h.insert(k2.replace('-', "_"), yaml_val(v));
            } else if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                h.insert(k.replace('-', "_"), yaml_val(&args[i + 1]));
                i += 1;
            } else {
                h.insert(k.replace('-', "_"), serde_yaml::Value::Bool(true));
            }
        }
        i += 1;
    }
    h
}

fn yaml_val(s: &str) -> serde_yaml::Value {
    if let Ok(i) = s.parse::<i64>() {
        return serde_yaml::Value::Number(i.into());
    }
    if let Ok(f) = s.parse::<f64>() {
        return serde_yaml::Value::Number(f.into());
    }
    serde_yaml::Value::String(s.into())
}

fn dt(s: &str) -> crate::contract_types::DType {
    serde_yaml::from_str(s).unwrap_or(crate::contract_types::DType::F64)
}

pub fn run(env: &Env, a: &BaselineArgs) -> Res<Outcome> {
    let entry = shell_split(&a.entry);
    let project = std::path::absolute(&env.project).map_err(|e| e.to_string())?;
    let out = std::path::absolute(env.path(&a.out)).map_err(|e| e.to_string())?;
    let cfg_path = project.join(".tfa").join("native.yaml");
    let cfg: NativeCfg = match std::fs::read_to_string(&cfg_path) {
        Ok(t) => serde_yaml::from_str(&t).map_err(|e| format!("{}: {e}", cfg_path.display()))?,
        Err(_) => NativeCfg::default(),
    };
    let work = project.join(".tfa").join("native");
    let src = cfg.source.clone().map(|s| project.join(s)).unwrap_or_else(|| project.clone());
    if !src.join("CMakeLists.txt").exists() {
        return Ok(fail(&format!("no CMakeLists.txt in {}", src.display()),
            "native references are built from CMake sources: set `source: <dir with CMakeLists.txt>` in .tfa/native.yaml", J::Null));
    }
    let target = cfg.target.clone().unwrap_or_else(|| Path::new(&entry[0]).file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string());
    let args: Vec<String> = entry[1..].to_vec();
    let seed = entry_seed(&args);
    let recdir = std::path::absolute(rec_dir(env)).map_err(|e| e.to_string())?;
    let t_all = std::time::Instant::now();
    let rel = |p: &Path| p.strip_prefix(&project).unwrap_or(p).display().to_string().replace('\\', "/");

    // ---- builds
    let tc = match toolchain(&cfg, &work) {
        Ok(t) => t,
        Err(e) => return Ok(fail(&e, "install GCC (MinGW-w64 on Windows) and CMake", J::Null)),
    };
    let rt = build_runtime(&tc, &recdir, &work)?;
    let rec_exe = match cmake_build(&tc, &src, &work.join("record"), "record", &target, &rt, &recdir, &cfg) {
        Ok(p) => p,
        Err(e) => return Ok(fail("record build failed", "see detail; the toolchain file is harness/native_rec/tfa_record.cmake", json!(e))),
    };
    let speed_exe = match cmake_build(&tc, &src, &work.join("speed"), "speed", &target, &rt, &recdir, &cfg) {
        Ok(p) => p,
        Err(e) => return Ok(fail("speed build failed", "see detail", json!(e))),
    };
    let t_build = t_all.elapsed().as_secs_f64();

    // ---- analysis of the record build
    let bin = analyze(&rec_exe, &cfg.counts, true)?;
    // only units compiled with our record flags (libgcc/libstdc++/the runtime carry their own -O2)
    let not_o0: Vec<&String> = bin.producers.iter().filter(|p| p.contains("-finstrument-functions")).filter(|p| {
        let last = p.split_whitespace().filter(|w| w.starts_with("-O")).last();
        last.is_some_and(|o| o != "-O0")
    }).collect();
    if !not_o0.is_empty() {
        return Ok(fail("record build is not -O0", "the project adds its own -O flag after CMAKE_<LANG>_FLAGS (add_compile_options / target_compile_options); \
            pass cmake_args that disable it in .tfa/native.yaml", json!(not_o0.iter().take(3).collect::<Vec<_>>())));
    }
    let tmp = out.join(".native");
    std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    for d in ["truth", "truth_lowp", "heldout", "rng"] {
        std::fs::create_dir_all(out.join(d)).map_err(|e| e.to_string())?;
    }
    let _ = std::fs::remove_file(out.join("truth").join("DONE"));

    // ---- discovery: every user function, call graph only
    let plan_d = tmp.join("plan_discover.txt");
    let all: BTreeSet<usize> = BTreeSet::new();
    write_plan(&plan_d, &bin, &all, None, None)?;
    let disc = run_rec(&rec_exe, &args, &project, &[("TFA_REC_MODE", "discover".into()), ("TFA_REC_PLAN", plan_d.display().to_string()),
        ("TFA_REC_META", tmp.join("discover.json").display().to_string()), ("TFA_REC_DISCOVER_S", cfg.discover_s.unwrap_or(15.0).to_string())])?;
    let sel = match select(&bin, &disc.meta, &cfg) {
        Ok(s) => s,
        Err(e) => return Ok(fail(&e, "see .tfa/baseline/.native/discover.json (call counts and edges by RVA)", J::Null)),
    };
    let clock = |i: usize| -> &'static str {
        let p = sel.per_driver.get(&i).copied().unwrap_or(0.0);
        if p >= 1.5 { "env_step" } else if p >= 0.5 { "iteration" } else { "once" }
    };
    let env_fns: Vec<usize> = sel.steps.iter().copied().filter(|&i| clock(i) == "env_step").collect();
    // perturbed: the first env-step function with writable float state arrays, else any step function with
    // them (e.g. the policy's commands when the simulator's state is a read-only named root), else the first
    let state_arr = |i: usize| bin.fns[i].leaves.iter().any(|l| l.writable && l.io & 1 != 0 && matches!(l.dtype, "f64" | "f32") && l.term != 'S' && l.term != 'N');
    let perturb = env_fns.iter().copied().find(|&i| state_arr(i)).or(sel.steps.iter().copied().find(|&i| state_arr(i)))
        .or(env_fns.first().copied()).or(sel.steps.first().copied());

    // ---- record
    let rec_set: BTreeSet<usize> = sel.steps.iter().copied().collect();
    let plan = tmp.join("plan.txt");
    write_plan(&plan, &bin, &rec_set, Some(sel.driver), perturb)?;
    let truth_p = out.join("truth").join(format!("seed{seed}.safetensors"));
    let rng_p = out.join("rng").join(format!("seed{seed}.safetensors"));
    let base_env = |m: &str| -> Vec<(&'static str, String)> {
        vec![("TFA_REC_MODE", "record".into()), ("TFA_REC_PLAN", plan.display().to_string()), ("TFA_REC_K", a.k.to_string()),
             ("TFA_REC_META", tmp.join(format!("{m}.json")).display().to_string())]
    };
    let mut e = base_env("record");
    e.push(("TFA_REC_TRUTH", truth_p.display().to_string()));
    e.push(("TFA_REC_RNG_OUT", rng_p.display().to_string()));
    let rec = run_rec(&rec_exe, &args, &project, &e)?;
    let k_done = rec.meta["driver_calls"].as_u64().unwrap_or(0);
    if k_done < a.k as u64 {
        return Ok(fail(&format!("the reference ran {k_done} of {} training steps ({}) before exiting", a.k, bin.fns[sel.driver].name),
            "run it longer (more iterations in --entry) or lower --k", json!({"stderr": rec.stderr.lines().rev().take(8).collect::<Vec<_>>()})));
    }
    let mut truth = st::read(&truth_p)?;
    // named roots (e.g. JSBSim property trees): element names of every `<obj>.props` vector
    if rec.meta["root_names"].as_object().is_some_and(|m| !m.is_empty()) {
        let roots: serde_json::Map<String, J> = rec.meta["root_names"].as_object().unwrap().iter()
            .map(|(k, v)| (k.clone(), json!({"names": v, "nondeterministic": []}))).collect();
        crate::util::write_json(&out.join("truth").join("roots.json"), &J::Object(roots))?;
    }

    // ---- the one measurement: speed build under fta-prof
    let steps_txt = out.join("steps.txt");
    let _ = std::fs::remove_file(&steps_txt);
    let prof = out.join("prof");
    let fp = match crate::baseline::fta_prof_path(env, a.fta_prof.as_deref()) {
        Ok(p) => std::path::absolute(&p).unwrap_or(p),
        Err(e) => return Ok(Outcome::fail(&e, "cargo build --release --manifest-path tools/Cargo.toml -p fta-prof, or pass --fta-prof")),
    };
    let drv = &bin.fns[sel.driver];
    let drv_rva = symbol_rva(&speed_exe, &drv.linkage, &drv.name)?;
    // problem size: n_env = config, else a hyperparameter, else the common std::vector length of the
    // env-step state, else env-step calls per driver call (one object per env, e.g. one FDM per aircraft)
    let hp = hyper(&args);
    let vec_len = |i: usize| -> Option<u64> {
        let f = rec.meta["fns"].as_array()?.iter().find(|f| hex(&f["rva"]) == bin.fns[i].rva)?;
        let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
        for l in f["leaves"].as_array()? {
            if l["name"].as_str()?.starts_with("self.") && l["shape"].as_array()?.len() == 1 {
                *counts.entry(l["shape"][0].as_u64()?).or_insert(0) += 1;
            }
        }
        counts.into_iter().filter(|(n, _)| *n > 1).max_by_key(|(_, c)| *c).map(|(n, _)| n)
    };
    let primary = env_fns.first().copied();
    let primary_per = primary.and_then(|p| sel.per_driver.get(&p).copied()).unwrap_or(1.0).round().max(1.0) as u64;
    let hp_n = ["n_env", "n_envs", "num_envs", "n_aircraft", "batch"].iter().find_map(|k| hp.get(*k).and_then(|v| v.as_u64()));
    let (n_env, env_per_step) = match (cfg.n_env.or(hp_n), primary.and_then(vec_len)) {
        (Some(n), _) if primary.and_then(vec_len) == Some(n) => (n, n * primary_per),
        (Some(n), _) => (n, if primary_per >= n { primary_per } else { n * primary_per }),
        (None, Some(v)) => (v, v * primary_per),
        (None, None) => (primary_per, primary_per),
    };
    let eps = a.env_per_step.unwrap_or(env_per_step);
    let mut c = Command::new(&fp);
    c.args(["--json", "run", "--out"]).arg(&prof).args(["--budget", &a.budget.to_string(), "--steps-file"]).arg(&steps_txt)
        .args(["--env-per-step", &eps.to_string()]).arg("--").arg(&speed_exe).args(&args).current_dir(&project)
        .env("TFA_REC_MODE", "speed").env("TFA_REC_DRIVER_RVA", format!("{drv_rva:x}")).env("TFA_REC_STEPS", &steps_txt);
    let lock = crate::util::gpu_lock();
    let o = c.output().map_err(|e| format!("{}: {e}", fp.display()))?;
    drop(lock);
    let summary: J = std::fs::read_to_string(prof.join("summary.json")).ok().and_then(|t| serde_json::from_str(&t).ok())
        .or_else(|| String::from_utf8_lossy(&o.stdout).lines().rev().find_map(|l| serde_json::from_str(l).ok())).unwrap_or(J::Null);
    let speed = crate::baseline::speed_from(&summary, eps, &rel(&prof));
    save(&out.join("speed.json"), &speed)?;

    // ---- replays (unmeasured)
    let mut errors: BTreeMap<String, String> = BTreeMap::new();
    // (a) recorded draws injected: must be bit-identical
    let mut e = base_env("replay_rng");
    let rt_p = tmp.join("replay_rng.safetensors");
    e.push(("TFA_REC_TRUTH", rt_p.display().to_string()));
    e.push(("TFA_REC_INJECT", rng_p.display().to_string()));
    let rep = run_rec(&rec_exe, &args, &project, &e)?;
    let mut got = st::read(&rt_p)?;
    // named-root elements that differ although every draw was replayed: memory the reference reads before
    // writing it (e.g. JSBSim gear/orbital properties before their first update). Not state: masked (NaN)
    // in every truth file, listed in truth/roots.json
    let nd = nondeterministic(&truth, &got);
    if !nd.is_empty() {
        mask(&mut truth, &nd);
        mask(&mut got, &nd);
        st::write(&truth_p, &truth)?;
        if let Some(m) = rec.meta["root_names"].as_object() {
            let mut roots = serde_json::Map::new();
            for (key, names) in m {
                let names: Vec<&str> = names.as_array().map(|v| v.iter().filter_map(|x| x.as_str()).collect()).unwrap_or_default();
                let bad: Vec<&str> = nd.get(key).map(|s| s.iter().filter_map(|&i| names.get(i).copied()).collect()).unwrap_or_default();
                roots.insert(key.clone(), json!({"names": names, "nondeterministic": bad}));
            }
            crate::util::write_json(&out.join("truth").join("roots.json"), &J::Object(roots))?;
        }
    }
    let (ident, compared, first) = identical(&truth, &got);
    let replay = json!({"identical": ident, "compared": compared, "first_diff": first, "inject_hits": rep.meta["inject_hits"], "inject_miss": rep.meta["inject_miss"],
        "inject_first_miss": rep.meta["inject_first_miss"]});
    crate::util::write_json(&out.join("truth").join("replay.json"), &replay)?;
    // (b) low precision
    let lowp = a.lowp.clone().unwrap_or_else(|| "auto".into());
    let lp_p = out.join("truth_lowp").join(format!("seed{seed}.safetensors"));
    let mut e = base_env("lowp");
    e.push(("TFA_REC_TRUTH", lp_p.display().to_string()));
    e.push(("TFA_REC_INJECT", rng_p.display().to_string()));
    e.push(("TFA_REC_LOWP_FROM", truth_p.display().to_string()));
    e.push(("TFA_REC_LOWP", lowp.clone()));
    let mut lowp_rep = json!({});
    let mut fp32_ok = true;
    match run_rec(&rec_exe, &args, &project, &e).and_then(|_| st::read(&lp_p)) {
        Ok(mut lo) => {
            if !nd.is_empty() {
                mask(&mut lo, &nd);
                st::write(&lp_p, &lo)?;
            }
            let mut worst: BTreeMap<String, Vec<f64>> = BTreeMap::new();
            for (k, t) in &truth {
                if !k.contains("/out/") || !matches!(t.dtype, crate::contract_types::DType::F64 | crate::contract_types::DType::F32) {
                    continue;
                }
                let Some(l) = lo.get(k).filter(|l| l.shape == t.shape) else { continue };
                let (h, lv) = (t.to_f64(), l.to_f64());
                // non-finite elements (e.g. unset properties) are compared for equality elsewhere, not scaled here
                // non-finite elements (e.g. unset properties) are compared for equality elsewhere, not scaled here;
                // a named root mixes unrelated quantities (angles, feet, pounds): relative per element
                let named = k.ends_with(".props") || k.contains(".props@");
                let scale = h.iter().filter(|x| x.is_finite()).fold(0f64, |m, x| m.max(x.abs())).max(1e-30);
                let d = h.iter().zip(&lv).filter(|(a, b)| a.is_finite() && b.is_finite())
                    .fold(0f64, |m, (a, b)| m.max(if named { (a - b).abs() / a.abs().max(1e-3) } else { (a - b).abs() / scale }));
                worst.entry(k.rsplit_once('@').map(|x| x.0).unwrap_or(k).to_string()).or_default().push(d);
            }
            let p99 = |v: &mut Vec<f64>| {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                v[((v.len() as f64 - 1.0) * 0.99).round() as usize]
            };
            let mut by: BTreeMap<String, f64> = BTreeMap::new();
            for (k, mut v) in worst {
                by.insert(k, p99(&mut v));
            }
            let f64_rel = by.iter().filter(|(k, _)| truth.iter().any(|(n, t)| n.starts_with(k.as_str()) && t.dtype == crate::contract_types::DType::F64)).map(|(_, v)| *v).fold(0f64, f64::max);
            fp32_ok = f64_rel < 1e-4;
            lowp_rep = json!({"file": rel(&lp_p), "tensors": lo.len(), "f64_p99_rel": f64_rel, "fp32_ok": fp32_ok, "p99_by_output": by,
                "method": "each recorded call restarted from its recorded inputs rounded to low precision (f64->f32, f32->bf16 for auto), computed by the reference, outputs rounded the same way"});
        }
        Err(e) => {
            errors.insert("lowp".into(), e);
        }
    }
    // (c) held-out seeds
    let mut heldout = vec![];
    for s in 1..=a.heldout_seeds as u64 {
        let hs = seed + s;
        let Some(hargs) = replace_seed(&args, hs) else {
            errors.insert("heldout".into(), "the entry has no --seed argument: held-out seeds need `--seed N` in --entry".into());
            break;
        };
        let mut e = base_env(&format!("seed{hs}"));
        let hp_ = out.join("heldout").join(format!("seed{hs}.safetensors"));
        e.push(("TFA_REC_TRUTH", hp_.display().to_string()));
        e.push(("TFA_REC_RNG_OUT", out.join("rng").join(format!("seed{hs}.safetensors")).display().to_string()));
        match run_rec(&rec_exe, &hargs, &project, &e) {
            Ok(_) => {
                // a held-out run identical to the visible one means --seed does not reach the RNG
                if let Ok(h) = st::read(&hp_) {
                    if identical(&truth, &h).0 {
                        errors.insert("heldout".into(), format!("seed {hs} recorded the same truth as seed {seed}: --seed does not change the run"));
                    }
                }
                if !nd.is_empty() {
                    if let Ok(mut h) = st::read(&hp_) {
                        mask(&mut h, &nd);
                        st::write(&hp_, &h)?;
                    }
                }
                heldout.push(rel(&hp_));
            }
            Err(e) => {
                errors.insert(format!("heldout{hs}"), e);
            }
        }
    }
    // (d) horizon
    let mut e = base_env("horizon");
    let hz_p = tmp.join("horizon.safetensors");
    e.push(("TFA_REC_TRUTH", hz_p.display().to_string()));
    e.push(("TFA_REC_INJECT", rng_p.display().to_string()));
    e.push(("TFA_REC_PERTURB_ULP", "1".into()));
    let lo = st::read(&lp_p).ok();
    let mut horizon = json!({});
    match run_rec(&rec_exe, &args, &project, &e).and_then(|r| st::read(&hz_p).map(|t| (r, t))) {
        Ok((hr, mut got)) => {
            mask(&mut got, &nd);
            let eps32 = f32::EPSILON as f64;
            let mut per: BTreeMap<String, u64> = BTreeMap::new();
            for &i in &env_fns {
                let f = &bin.fns[i];
                let pre = disc.meta["fns"].as_array().and_then(|v| v.iter().find(|x| hex(&x["rva"]) == f.rva)).and_then(|x| x["pre"].as_u64()).unwrap_or(0);
                let pre = rec.meta["fns"].as_array().and_then(|v| v.iter().find(|x| hex(&x["rva"]) == f.rva)).and_then(|x| x["pre"].as_u64()).unwrap_or(pre);
                let recn = rec.meta["fns"].as_array().and_then(|v| v.iter().find(|x| hex(&x["rva"]) == f.rva)).and_then(|x| x["calls_recorded"].as_u64()).unwrap_or(0);
                for l in f.leaves.iter().filter(|l| l.io & 2 != 0) {
                    let mut h = recn.saturating_sub(pre);
                    for c in pre..recn {
                        let n = format!("{}/out/{}@{c}", f.name, l.name);
                        let (Some(t), Some(g)) = (truth.get(&n), got.get(&n)) else { h = c - pre; break };
                        let bad = if t.shape != g.shape { true } else if matches!(t.dtype, crate::contract_types::DType::F64 | crate::contract_types::DType::F32) {
                            let (tv, gv) = (t.to_f64(), g.to_f64());
                            let lv = lo.as_ref().and_then(|lo| lo.get(&n)).filter(|x| x.shape == t.shape).map(|x| x.to_f64());
                            let sc = 4.0 * eps32 * tv.iter().filter(|x| x.is_finite()).fold(0f64, |m, x| m.max(x.abs()));
                            // named roots mix units: per-element scale
                            let named = l.term == 'N';
                            tv.iter().zip(&gv).enumerate().any(|(j, (a, b))| if !(a.is_finite() && b.is_finite()) { a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()) }
                                else { (a - b).abs() > if named { 4.0 * eps32 * a.abs() } else { sc } + lv.as_ref().map(|l| 2.0 * (l[j] - a).abs()).filter(|x| x.is_finite()).unwrap_or(0.0) })
                        } else { t.data != g.data };
                        if bad {
                            h = c - pre;
                            break;
                        }
                    }
                    per.insert(format!("{}/out/{}", f.name, l.name), h);
                }
            }
            let h = per.values().copied().min().unwrap_or(0);
            horizon = json!({"seed": seed, "perturb_ulp": 1, "perturb_dtype": "f32", "perturbed": hr.meta["perturbed"], "h": h,
                "unit": "env-step calls after the perturbation", "per_name": per});
            crate::util::write_json(&out.join("horizon.json"), &horizon)?;
        }
        Err(e) => {
            errors.insert("horizon".into(), e);
        }
    }
    // (e) L3: episodes from an env-step function with reward and done outputs, else per-step state statistics
    let mut l3: st::Tensors = BTreeMap::new();
    let mut invariants = vec![];
    let mut l3_source = String::new();
    'ep: for &i in &env_fns {
        let f = &bin.fns[i];
        let rl = f.leaves.iter().find(|l| l.io & 2 != 0 && l.name.to_lowercase().contains("reward") && matches!(l.dtype, "f64" | "f32"));
        let dl = f.leaves.iter().find(|l| l.io & 2 != 0 && l.name.to_lowercase().contains("done"));
        let (Some(rl), Some(dl)) = (rl, dl) else { continue };
        let (mut acc_r, mut acc_l): (Vec<f64>, Vec<f64>) = (vec![], vec![]);
        let (mut rets, mut lens) = (vec![], vec![]);
        for c in 0.. {
            let (Some(r), Some(d)) = (truth.get(&format!("{}/out/{}@{c}", f.name, rl.name)), truth.get(&format!("{}/out/{}@{c}", f.name, dl.name))) else { break };
            let (r, d) = (r.to_f64(), d.to_f64());
            if acc_r.len() != r.len() {
                acc_r = vec![0.0; r.len()];
                acc_l = vec![0.0; r.len()];
            }
            for j in 0..r.len().min(d.len()) {
                acc_r[j] += r[j];
                acc_l[j] += 1.0;
                if d[j] != 0.0 {
                    rets.push(acc_r[j]);
                    lens.push(acc_l[j]);
                    acc_r[j] = 0.0;
                    acc_l[j] = 0.0;
                }
            }
        }
        if !rets.is_empty() {
            l3.insert("ep_return".into(), st::T::from_f64(crate::contract_types::DType::F32, vec![rets.len()], &rets));
            l3.insert("ep_len".into(), st::T::from_f64(crate::contract_types::DType::F32, vec![lens.len()], &lens));
            invariants.push(Invariant { name: "ep_return".into(), kind: "per_episode".into(), text: "sum of rewards per finished episode".into() });
            invariants.push(Invariant { name: "ep_len".into(), kind: "per_episode".into(), text: "env steps per finished episode".into() });
            l3_source = format!("{}/out/{} + {}", f.name, rl.name, dl.name);
            break 'ep;
        }
    }
    if l3.is_empty() {
        // no episodes: per-step distributions of the first float outputs of the env-step functions
        for &i in env_fns.iter().chain(sel.steps.iter()) {
            let f = &bin.fns[i];
            for l in f.leaves.iter().filter(|l| l.io & 2 != 0 && matches!(l.dtype, "f64" | "f32")) {
                if invariants.len() >= 6 {
                    break;
                }
                let mut v = vec![];
                for c in 0.. {
                    let Some(t) = truth.get(&format!("{}/out/{}@{c}", f.name, l.name)) else { break };
                    v.extend(t.to_f64());
                }
                let spread = v.iter().fold((f64::MAX, f64::MIN), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
                if v.len() < 16 || spread.1 - spread.0 <= 0.0 || !spread.0.is_finite() {
                    continue;
                }
                let name = format!("inv/{}.{}", f.name, l.name);
                if l3.contains_key(&name) {
                    continue;
                }
                l3.insert(name.clone(), st::T::from_f64(crate::contract_types::DType::F64, vec![v.len()], &v));
                invariants.push(Invariant { name, kind: "per_step".into(), text: "values over every recorded call (no episodes in the reference)".into() });
            }
        }
        l3_source = "per-step state outputs".into();
    }
    if l3.is_empty() {
        errors.insert("l3".into(), "no reward/done outputs and no varying float outputs: L3 truth not derivable".into());
    } else {
        st::write(&out.join("truth").join("l3.safetensors"), &l3)?;
    }

    // ---- spec.yaml
    let meta_fn = |i: usize| rec.meta["fns"].as_array().and_then(|v| v.iter().find(|x| hex(&x["rva"]) == bin.fns[i].rva)).cloned().unwrap_or(J::Null);
    let mut step_fns = vec![];
    let mut state: Vec<TensorSpec> = vec![];
    let mut state_seen = BTreeSet::new();
    for &i in &sel.steps {
        let f = &bin.fns[i];
        let m = meta_fn(i);
        let shape_of = |n: &str| -> Vec<crate::contract_types::Dim> {
            m["leaves"].as_array().and_then(|v| v.iter().find(|l| l["name"] == n)).and_then(|l| l["shape"].as_array())
                .map(|s| s.iter().map(|d| serde_yaml::from_str(&d.to_string()).unwrap()).collect()).unwrap_or_default()
        };
        let role = |l: &Leaf| -> Option<String> {
            let n = l.name.to_lowercase();
            if n.contains("reward") { Some("reward".into()) } else if n.contains("done") { Some("done".into()) }
            else if l.name.starts_with("self.") && clock(i) == "env_step" { Some("sim_state".into()) }
            else if l.name.starts_with("self.") || l.name.contains('.') { Some("params".into()) } else { None }
        };
        let recorded: BTreeSet<String> = m["leaves"].as_array().into_iter().flatten().filter_map(|l| l["name"].as_str().map(String::from)).collect();
        let ts = |io: u8| -> Vec<TensorSpec> {
            f.leaves.iter().filter(|l| l.io & io != 0 && recorded.contains(&l.name)).map(|l| TensorSpec { name: l.name.clone(), shape: shape_of(&l.name), dtype: dt(l.dtype), role: role(l) }).collect()
        };
        for l in f.leaves.iter().filter(|l| l.io & 2 != 0 && l.name.starts_with("self.") && recorded.contains(&l.name)) {
            if state_seen.insert(l.name.clone()) {
                state.push(TensorSpec { name: l.name.clone(), shape: shape_of(&l.name), dtype: dt(l.dtype), role: role(l) });
            }
        }
        step_fns.push(StepFn { calls_before_training: m["pre"].as_u64().unwrap_or(0), name: f.name.clone(), where_: f.where_.clone(), clock: clock(i).into(), calls: m["calls"].as_u64().unwrap_or(0),
            calls_recorded: m["calls_recorded"].as_u64().unwrap_or(0), inputs: ts(1), outputs: ts(2) });
    }
    let by_rva: HashMap<u64, usize> = bin.fns.iter().enumerate().map(|(i, f)| (f.rva, i)).collect();
    let mut rng_sites = vec![];
    for r in rec.meta["rng"].as_array().into_iter().flatten() {
        let caller = by_rva.get(&hex(&r["caller"])).map(|&i| &bin.fns[i]);
        let kind = r["kind"].as_str().unwrap_or("").to_string();
        rng_sites.push(RngSite { name: format!("{}.{kind}", caller.map(|f| f.name.as_str()).unwrap_or("<toplevel>")), kind, dtype: dt(r["dtype"].as_str().unwrap_or("u32")),
            where_: caller.map(|f| f.where_.clone()).unwrap_or_default(), calls: r["calls"].as_u64().unwrap_or(0), draws: r["draws"].as_u64().unwrap_or(0), args: None });
    }
    let mut dims = BTreeMap::new();
    dims.insert("n_env".to_string(), crate::contract_types::Dim::N(n_env as i64));
    let mut problem_size = BTreeMap::new();
    problem_size.insert("n_env".to_string(), n_env as i64);
    if primary_per > 1 && primary_per != n_env {
        problem_size.insert("t_len".to_string(), primary_per as i64);
        dims.insert("t_len".to_string(), crate::contract_types::Dim::N(primary_per as i64));
    }
    let names: String = bin.fns.iter().map(|f| f.name.to_lowercase()).collect::<Vec<_>>().join(" ");
    let algo = ["ppo", "sac", "dqn", "a2c", "td3", "ddpg", "reinforce", "pg_update"].iter().find(|a| names.contains(*a)).map(|a| if *a == "pg_update" { "pg" } else { a }).unwrap_or("unknown");
    let spec = Spec {
        version: 1,
        entry: entry.clone(),
        algo_guess: algo.into(),
        fp32_ok,
        k: k_done,
        seeds: vec![seed],
        step_unit: "iteration".into(),
        env_per_step: eps,
        dims,
        problem_size,
        state,
        rng_sites,
        step_fns,
        hyperparameters: hp,
        network: None,
        invariants,
    };
    spec.save(&out.join("spec.yaml"))?;
    let needs: BTreeMap<String, Vec<String>> = sel.steps.iter().map(|&i| &bin.fns[i]).filter(|f| !f.needs.is_empty()).map(|f| (f.name.clone(), f.needs.clone())).collect();
    let native = json!({"record_exe": rel(&rec_exe), "speed_exe": rel(&speed_exe), "toolchain": {"cxx": tc.cxx, "specs": tc.specs},
        "producers": bin.producers.iter().take(3).collect::<Vec<_>>(), "driver": {"name": drv.name, "where": drv.where_, "why": sel.why, "speed_rva": format!("{drv_rva:x}")},
        "step_fns": sel.steps.iter().map(|&i| json!({"name": bin.fns[i].name, "clock": clock(i), "per_driver_call": sel.per_driver.get(&i), "leaves": bin.fns[i].leaves.len()})).collect::<Vec<_>>(),
        "needs": needs, "build_s": t_build, "record_s": rec.meta["record_s"], "truth_bytes": rec.meta["truth_bytes"], "l3_source": l3_source,
        "n_env": n_env, "env_per_step": eps, "lowp": lowp_rep, "errors": errors});
    crate::util::write_json(&out.join("native.json"), &native)?;
    std::fs::write(out.join("truth").join("DONE"), json!({"seed": seed, "k": k_done, "driver": drv.name, "native": true}).to_string()).map_err(|e| e.to_string())?;

    // ---- verdict
    let mut need: Vec<PathBuf> = vec![out.join("spec.yaml"), truth_p.clone(), lp_p.clone(), rng_p.clone(), out.join("speed.json"), out.join("horizon.json"), prof.join("summary.json"), out.join("truth").join("l3.safetensors")];
    for s in 1..=a.heldout_seeds as u64 {
        need.push(out.join("heldout").join(format!("seed{}.safetensors", seed + s)));
    }
    let missing: Vec<String> = need.iter().filter(|p| !p.exists()).map(|p| rel(p)).collect();
    let data = json!({"out": rel(&out), "speed": speed, "spec": {"step_fns": spec.step_fns.len(), "rng_sites": spec.rng_sites.len(), "k": spec.k, "env_per_step": spec.env_per_step},
        "replay": {"replay": replay, "lowp": lowp_rep, "horizon": horizon, "heldout": heldout, "errors": errors}, "native": native, "missing": missing, "fta_prof": fp.display().to_string()});
    if !missing.is_empty() || !ident || !errors.is_empty() {
        let what = if !ident { format!("replay with recorded RNG differs at {}", replay["first_diff"]["name"]) }
            else if !missing.is_empty() { format!("outputs missing: {}", missing.join(", ")) } else { format!("replay errors: {}", serde_json::to_string(&errors).unwrap_or_default()) };
        let hint = if !ident { "a random source the recorder does not hook (std::random_device, another engine, time, threads, uninitialised memory); see truth/replay.json" }
            else { "see .tfa/baseline/native.json" };
        return Ok(Outcome::new("fail", data, format!("FAIL baseline (native) {what}\nhint: {hint}")));
    }
    let names: Vec<&str> = sel.steps.iter().take(6).map(|&i| bin.fns[i].name.as_str()).collect();
    let text = format!(
        "baseline (native): {} env-steps/s ({:.1} steps/s x {} env/step), confidence {}, stop: {}\n\
         driver {} ; {} step fns ({}{}), {} rng sites, k={} -> {}/spec.yaml\n\
         replays: rng identical ({} tensors), lowp {} (fp32_ok {}), heldout seeds {}, horizon h={}\n\
         -> {}/{{prof,truth,truth_lowp,heldout,rng,speed.json,horizon.json,native.json}}",
        fmt_num(speed.env_steps_per_s), speed.steps_per_s, eps, speed.confidence, speed.stop, drv.name, spec.step_fns.len(), names.join(", "),
        if sel.steps.len() > 6 { ", ..." } else { "" }, spec.rng_sites.len(), k_done, rel(&out), compared, lowp, fp32_ok, a.heldout_seeds, horizon["h"], rel(&out));
    Ok(Outcome::new("pass", data, text))
}

fn fmt_num(v: f64) -> String {
    if v >= 1e6 { format!("{:.2}M", v / 1e6) } else if v >= 1e3 { format!("{:.1}k", v / 1e3) } else { format!("{v:.1}") }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_detection() {
        assert!(!is_native(&["python".into(), "train.py".into()]));
        assert!(!is_native(&["C:/py/python3.exe".into()]));
        assert!(!is_native(&["train.py".into()]));
        assert!(is_native(&["build/pendulum_pg".into(), "--seed".into(), "0".into()]));
    }
    #[test]
    fn seeds() {
        let a: Vec<String> = ["--iters", "5", "--seed", "3"].iter().map(|s| s.to_string()).collect();
        assert_eq!(entry_seed(&a), 3);
        assert_eq!(replace_seed(&a, 7).unwrap()[3], "7");
        assert!(replace_seed(&a[..2], 1).is_none());
    }
    #[test]
    fn fbreg() {
        assert_eq!(parse_fbreg(&[0x91, 0x00]), Some((0, false)));
        assert_eq!(parse_fbreg(&[0x91, 0x70, 0x06]), Some((-16, true)));
        assert_eq!(parse_fbreg(&[0x50]), None);
    }
}
