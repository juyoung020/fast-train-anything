//! Programmatic query over a profile: a columnar event store + a small SQL-like language / typed API.
//!
//! Store: tables `gpu`, `cpu`, `kernels`, `device`, `findings`, one column per field (numbers as f64,
//! strings dictionary-encoded as u32 codes). Built once from the session and cached next to it as
//! `events.fcol` (own binary format, keyed by the session file's size + mtime), so later queries skip
//! parsing the session.
//!
//! Language (`fta-prof query <dir> "<sql>"`, MCP `fta_prof_query`):
//! `SELECT <col | agg(col) | count(*) | *> [AS name], ... FROM <table> [WHERE <cond>] [GROUP BY col, ...]
//!  [ORDER BY <output column> [ASC|DESC]] [LIMIT n]`
//! cond: `col <op> literal` with `= != < <= > >= ~` (regex) and `LIKE` (`%` wildcard), `AND`, `OR`, `NOT`, `( )`.
//! aggs: count sum avg min max p50 p90 p99. Typed API: [`Query`] / [`run`].
//! Filters run column-at-a-time over a selection vector; grouping hashes dictionary codes.
use fta_prof_model::{CpuState, GpuEventKind, Session};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub enum ColData { Num(Vec<f64>), Str { codes: Vec<u32>, dict: Vec<String> } }
#[derive(Debug, Clone, PartialEq)]
pub struct Col { pub name: String, pub data: ColData }
#[derive(Debug, Clone, PartialEq)]
pub struct Table { pub name: String, pub rows: usize, pub cols: Vec<Col> }
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Store { pub tables: Vec<Table> }

struct StrCol { codes: Vec<u32>, dict: Vec<String>, map: HashMap<String, u32> }
impl StrCol {
    fn new() -> Self { StrCol { codes: vec![], dict: vec![], map: HashMap::new() } }
    fn push(&mut self, s: &str) {
        let c = match self.map.get(s) { Some(&c) => c, None => { let c = self.dict.len() as u32; self.dict.push(s.to_string()); self.map.insert(s.to_string(), c); c } };
        self.codes.push(c);
    }
    fn col(self, name: &str) -> Col { Col { name: name.into(), data: ColData::Str { codes: self.codes, dict: self.dict } } }
}
fn num(name: &str, v: Vec<f64>) -> Col { Col { name: name.into(), data: ColData::Num(v) } }

impl Store {
    pub fn table(&self, name: &str) -> Option<&Table> { self.tables.iter().find(|t| t.name == name) }

    pub fn from_session(s: &Session) -> Store {
        let t0 = s.t0();
        let us = |ns: u64| ns.saturating_sub(t0) as f64 / 1000.0;
        // gpu
        let n = s.gpu.len();
        let (mut kind, mut name) = (StrCol::new(), StrCol::new());
        let mut c: Vec<Vec<f64>> = vec![Vec::with_capacity(n); 12];
        for e in &s.gpu {
            kind.push(e.kind.category());
            name.push(&e.kind.name());
            let (bytes, grid, block, regs, smem) = match &e.kind {
                GpuEventKind::Kernel { grid, block, smem_dyn, regs, .. } => (0, grid.iter().map(|&x| x as u64).product::<u64>(), block.iter().map(|&x| x as u64).product::<u64>(), *regs as u64, *smem_dyn as u64),
                GpuEventKind::Memcpy { bytes, .. } | GpuEventKind::Memset { bytes } => (*bytes, 0, 0, 0, 0),
                _ => (0, 0, 0, 0, 0),
            };
            for (i, v) in [us(e.start_ns), us(e.end_ns), e.dur_ns() as f64 / 1000.0, e.stream as f64, e.ctx as f64, e.corr_id as f64,
                e.thread.unwrap_or(0) as f64, bytes as f64, grid as f64, block as f64, regs as f64, smem as f64].into_iter().enumerate() { c[i].push(v); }
        }
        let names = ["start_us", "end_us", "dur_us", "stream", "ctx", "corr", "thread", "bytes", "grid", "block", "regs", "smem_dyn"];
        let mut cols = vec![kind.col("kind"), name.col("name")];
        cols.extend(names.iter().zip(c).map(|(n, v)| num(n, v)));
        let gpu = Table { name: "gpu".into(), rows: n, cols };
        // cpu samples
        let (mut state, mut reason, mut leaf, mut module, mut stack, mut lang) = (StrCol::new(), StrCol::new(), StrCol::new(), StrCol::new(), StrCol::new(), StrCol::new());
        let (mut ts, mut th, mut depth) = (vec![], vec![], vec![]);
        for x in &s.cpu {
            ts.push(us(x.ts_ns)); th.push(x.thread as f64); depth.push(x.stack.len() as f64);
            match &x.state { CpuState::Running => { state.push("running"); reason.push(""); } CpuState::Ready => { state.push("ready"); reason.push(""); } CpuState::Waiting { reason: r } => { state.push("waiting"); reason.push(r); } }
            let l = x.stack.last();
            leaf.push(l.map(|f| f.func.as_str()).unwrap_or(""));
            module.push(l.map(|f| f.module.as_str()).unwrap_or(""));
            lang.push(l.map(|f| match f.lang { fta_prof_model::Lang::Python => "python", fta_prof_model::Lang::Rust => "rust", _ => "native" }).unwrap_or(""));
            stack.push(&x.stack.iter().map(|f| f.func.as_str()).collect::<Vec<_>>().join(";"));
        }
        let cpu = Table { name: "cpu".into(), rows: s.cpu.len(), cols: vec![num("ts_us", ts), num("thread", th), state.col("state"), reason.col("reason"), leaf.col("leaf"), module.col("module"), lang.col("lang"), stack.col("stack"), num("depth", depth)] };
        // kernels
        let ks = if s.kernels.is_empty() { s.kernel_totals() } else { s.kernels.clone() };
        let (mut kn, mut bound) = (StrCol::new(), StrCol::new());
        let mut kc: Vec<Vec<f64>> = vec![vec![]; 7];
        for k in &ks {
            kn.push(&k.name);
            bound.push(k.sol.as_ref().map(|x| x.bound.as_str()).unwrap_or(""));
            let si = k.static_info.clone().unwrap_or_default();
            for (i, v) in [k.calls as f64, k.total_ns as f64 / 1000.0, if k.calls > 0 { k.total_ns as f64 / 1000.0 / k.calls as f64 } else { 0.0 },
                k.sol.as_ref().map(|x| x.achieved_bw_pct).unwrap_or(0.0), k.sol.as_ref().map(|x| x.achieved_flops_pct).unwrap_or(0.0), si.regs as f64, (si.spill_load_b + si.spill_store_b) as f64].into_iter().enumerate() { kc[i].push(v); }
        }
        let mut cols = vec![kn.col("name"), bound.col("bound")];
        cols.extend(["calls", "total_us", "avg_us", "bw_pct", "flops_pct", "regs", "spill_b"].iter().zip(kc).map(|(n, v)| num(n, v)));
        let kernels = Table { name: "kernels".into(), rows: ks.len(), cols };
        // device counters
        let mut thr = StrCol::new();
        let mut dc: Vec<Vec<f64>> = vec![vec![]; 7];
        for d in &s.device {
            thr.push(&d.throttle.join(","));
            for (i, v) in [us(d.ts_ns), d.sm_clock_mhz as f64, d.mem_clock_mhz as f64, d.power_w, d.temp_c as f64, d.util_gpu as f64, d.util_mem as f64].into_iter().enumerate() { dc[i].push(v); }
        }
        let mut cols: Vec<Col> = ["ts_us", "sm_mhz", "mem_mhz", "power_w", "temp_c", "util_gpu", "util_mem"].iter().zip(dc).map(|(n, v)| num(n, v)).collect();
        cols.push(thr.col("throttle"));
        let device = Table { name: "device".into(), rows: s.device.len(), cols };
        // findings
        let (mut id, mut wh, mut ev, mut act) = (StrCol::new(), StrCol::new(), StrCol::new(), StrCol::new());
        let (mut sev, mut conf, mut gain) = (vec![], vec![], vec![]);
        for f in &s.findings { id.push(&f.id); wh.push(&f.where_); ev.push(&f.evidence); act.push(&f.action); sev.push(f.severity); conf.push(f.confidence); gain.push(f.expected_gain); }
        let findings = Table { name: "findings".into(), rows: s.findings.len(), cols: vec![id.col("id"), num("severity", sev), wh.col("where"), num("confidence", conf), num("gain", gain), act.col("action"), ev.col("evidence")] };
        Store { tables: vec![gpu, cpu, kernels, device, findings] }
    }

    // ---- binary file: "FTACOL01" key:u64 ntables { name rows ncols { name type(0 num,1 str) data } }
    pub fn write(&self, key: u64, w: &mut impl Write) -> std::io::Result<()> {
        let s = |w: &mut dyn Write, x: &str| -> std::io::Result<()> { w.write_all(&(x.len() as u32).to_le_bytes())?; w.write_all(x.as_bytes()) };
        w.write_all(b"FTACOL01")?; w.write_all(&key.to_le_bytes())?; w.write_all(&(self.tables.len() as u32).to_le_bytes())?;
        for t in &self.tables {
            s(w, &t.name)?; w.write_all(&(t.rows as u64).to_le_bytes())?; w.write_all(&(t.cols.len() as u32).to_le_bytes())?;
            for c in &t.cols {
                s(w, &c.name)?;
                match &c.data {
                    ColData::Num(v) => { w.write_all(&[0])?; let mut b = Vec::with_capacity(v.len() * 8); for x in v { b.extend_from_slice(&x.to_le_bytes()); } w.write_all(&b)?; }
                    ColData::Str { codes, dict } => {
                        w.write_all(&[1])?; w.write_all(&(dict.len() as u32).to_le_bytes())?;
                        for d in dict { s(w, d)?; }
                        let mut b = Vec::with_capacity(codes.len() * 4); for x in codes { b.extend_from_slice(&x.to_le_bytes()); } w.write_all(&b)?;
                    }
                }
            }
        }
        Ok(())
    }
    pub fn read(b: &[u8]) -> Option<(u64, Store)> {
        let mut p = 0usize;
        let take = |p: &mut usize, n: usize| -> Option<&[u8]> { let s = b.get(*p..*p + n)?; *p += n; Some(s) };
        let u32_ = |p: &mut usize| -> Option<u32> { Some(u32::from_le_bytes(take(p, 4)?.try_into().ok()?)) };
        let u64_ = |p: &mut usize| -> Option<u64> { Some(u64::from_le_bytes(take(p, 8)?.try_into().ok()?)) };
        let st = |p: &mut usize| -> Option<String> { let n = u32_(p)? as usize; Some(String::from_utf8_lossy(take(p, n)?).into_owned()) };
        if take(&mut p, 8)? != b"FTACOL01" { return None; }
        let key = u64_(&mut p)?;
        let nt = u32_(&mut p)?;
        let mut tables = vec![];
        for _ in 0..nt {
            let name = st(&mut p)?; let rows = u64_(&mut p)? as usize; let nc = u32_(&mut p)?;
            let mut cols = vec![];
            for _ in 0..nc {
                let cn = st(&mut p)?;
                let ty = take(&mut p, 1)?[0];
                let data = if ty == 0 {
                    ColData::Num(take(&mut p, rows * 8)?.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
                } else {
                    let nd = u32_(&mut p)?;
                    let dict = (0..nd).map(|_| st(&mut p)).collect::<Option<Vec<_>>>()?;
                    let codes = take(&mut p, rows * 4)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                    ColData::Str { codes, dict }
                };
                cols.push(Col { name: cn, data });
            }
            tables.push(Table { name, rows, cols });
        }
        Some((key, Store { tables }))
    }
}

fn session_key(dir: &Path) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for f in ["session.bin", "session.json"] {
        if let Ok(m) = std::fs::metadata(dir.join(f)) {
            let mt = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos() as u64).unwrap_or(0);
            for x in [m.len(), mt] { h = (h ^ x).wrapping_mul(0x100000001b3); }
        }
    }
    h
}

/// Open (or build and cache) the columnar store of a profile directory. Returns (store, cache_hit).
pub fn open(dir: &Path) -> Result<(Store, bool), String> {
    let key = session_key(dir);
    let p = dir.join("events.fcol");
    if let Ok(mut f) = std::fs::File::open(&p) {
        let mut b = vec![]; let _ = f.read_to_end(&mut b);
        if let Some((k, s)) = Store::read(&b) { if k == key { return Ok((s, true)); } }
    }
    let s = Store::from_session(&crate::output::load_session(dir)?);
    let mut buf = std::io::BufWriter::new(std::fs::File::create(&p).map_err(|e| e.to_string())?);
    s.write(key, &mut buf).map_err(|e| e.to_string())?;
    Ok((s, false))
}

// ------------------------------------------------------------------ typed query
#[derive(Debug, Clone, PartialEq)]
pub enum Lit { Num(f64), Str(String) }
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Op { Eq, Ne, Lt, Le, Gt, Ge, Re, Like }
#[derive(Debug, Clone, PartialEq)]
pub enum Cond { Cmp(String, Op, Lit), And(Box<Cond>, Box<Cond>), Or(Box<Cond>, Box<Cond>), Not(Box<Cond>) }
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Agg { Count, Sum, Avg, Min, Max, P(f64) }
#[derive(Debug, Clone, PartialEq)]
pub enum Item { All, Col(String), Agg(Agg, Option<String>) }
#[derive(Debug, Clone, PartialEq)]
pub struct Query {
    pub table: String,
    pub items: Vec<(Item, String)>, // (item, output name)
    pub filter: Option<Cond>,
    pub group_by: Vec<String>,
    pub order_by: Option<(String, bool)>, // (output column, descending)
    pub limit: usize,
}

// ------------------------------------------------------------------ parser
#[derive(Debug, Clone, PartialEq)]
enum Tok { Id(String), Num(f64), Str(String), Sym(String) }

fn lex(s: &str) -> Result<Vec<Tok>, String> {
    let b: Vec<char> = s.chars().collect();
    let mut i = 0; let mut v = vec![];
    while i < b.len() {
        let c = b[i];
        if c.is_whitespace() { i += 1; continue; }
        if c == '\'' || c == '"' {
            let mut j = i + 1; let mut t = String::new();
            while j < b.len() && b[j] != c { t.push(b[j]); j += 1; }
            if j >= b.len() { return Err("unterminated string".into()); }
            v.push(Tok::Str(t)); i = j + 1; continue;
        }
        if c.is_ascii_digit() || (c == '-' && i + 1 < b.len() && b[i + 1].is_ascii_digit() && !matches!(v.last(), Some(Tok::Id(_)) | Some(Tok::Num(_)))) || (c == '.' && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
            let mut j = i + 1;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == '.') { j += 1; }
            let t: String = b[i..j].iter().collect();
            v.push(Tok::Num(t.parse().map_err(|_| format!("bad number {t}"))?)); i = j; continue;
        }
        if c.is_alphabetic() || c == '_' {
            let mut j = i;
            while j < b.len() && (b[j].is_alphanumeric() || b[j] == '_') { j += 1; }
            v.push(Tok::Id(b[i..j].iter().collect())); i = j; continue;
        }
        let two: String = b[i..(i + 2).min(b.len())].iter().collect();
        if ["!=", "<=", ">=", "<>"].contains(&two.as_str()) { v.push(Tok::Sym(if two == "<>" { "!=".into() } else { two })); i += 2; continue; }
        if "=<>~(),*".contains(c) { v.push(Tok::Sym(c.to_string())); i += 1; continue; }
        return Err(format!("unexpected character '{c}'"));
    }
    Ok(v)
}

struct Parser { t: Vec<Tok>, p: usize }
impl Parser {
    fn peek(&self) -> Option<&Tok> { self.t.get(self.p) }
    fn kw(&mut self, k: &str) -> bool { if matches!(self.peek(), Some(Tok::Id(x)) if x.eq_ignore_ascii_case(k)) { self.p += 1; true } else { false } }
    fn sym(&mut self, s: &str) -> bool { if matches!(self.peek(), Some(Tok::Sym(x)) if x == s) { self.p += 1; true } else { false } }
    fn ident(&mut self) -> Result<String, String> { match self.t.get(self.p).cloned() { Some(Tok::Id(x)) => { self.p += 1; Ok(x) } t => Err(format!("expected a name, got {t:?}")) } }
    fn item(&mut self) -> Result<(Item, String), String> {
        if self.sym("*") { return Ok((Item::All, "*".into())); }
        let id = self.ident()?;
        let it = if self.sym("(") {
            let agg = match id.to_ascii_lowercase().as_str() {
                "count" => Agg::Count, "sum" => Agg::Sum, "avg" | "mean" => Agg::Avg, "min" => Agg::Min, "max" => Agg::Max,
                "p50" | "median" => Agg::P(0.5), "p90" => Agg::P(0.9), "p95" => Agg::P(0.95), "p99" => Agg::P(0.99),
                x => return Err(format!("unknown aggregate {x}")),
            };
            let col = if self.sym("*") { None } else { Some(self.ident()?) };
            if !self.sym(")") { return Err("expected )".into()); }
            Item::Agg(agg, col)
        } else { Item::Col(id.clone()) };
        let name = if self.kw("as") { self.ident()? } else {
            match &it { Item::Agg(a, c) => format!("{}({})", format!("{a:?}").to_lowercase().replace("p(0.5)", "p50").replace("p(0.9)", "p90").replace("p(0.95)", "p95").replace("p(0.99)", "p99"), c.as_deref().unwrap_or("*")), Item::Col(c) => c.clone(), Item::All => "*".into() }
        };
        Ok((it, name))
    }
    fn cond(&mut self) -> Result<Cond, String> {
        let mut l = self.and()?;
        while self.kw("or") { l = Cond::Or(Box::new(l), Box::new(self.and()?)); }
        Ok(l)
    }
    fn and(&mut self) -> Result<Cond, String> {
        let mut l = self.not()?;
        while self.kw("and") { l = Cond::And(Box::new(l), Box::new(self.not()?)); }
        Ok(l)
    }
    fn not(&mut self) -> Result<Cond, String> {
        if self.kw("not") { return Ok(Cond::Not(Box::new(self.not()?))); }
        if self.sym("(") { let c = self.cond()?; if !self.sym(")") { return Err("expected )".into()); } return Ok(c); }
        let col = self.ident()?;
        let op = if self.kw("like") { Op::Like } else {
            match self.t.get(self.p).cloned() {
                Some(Tok::Sym(s)) => { self.p += 1; match s.as_str() { "=" => Op::Eq, "!=" => Op::Ne, "<" => Op::Lt, "<=" => Op::Le, ">" => Op::Gt, ">=" => Op::Ge, "~" => Op::Re, x => return Err(format!("bad operator {x}")) } }
                t => return Err(format!("expected an operator after {col}, got {t:?}")),
            }
        };
        let lit = match self.t.get(self.p).cloned() { Some(Tok::Num(n)) => Lit::Num(n), Some(Tok::Str(s)) => Lit::Str(s), Some(Tok::Id(s)) => Lit::Str(s), t => return Err(format!("expected a literal, got {t:?}")) };
        self.p += 1;
        Ok(Cond::Cmp(col, op, lit))
    }
}

impl Query {
    pub fn parse(sql: &str) -> Result<Query, String> {
        let mut p = Parser { t: lex(sql)?, p: 0 };
        if !p.kw("select") { return Err("query must start with SELECT".into()); }
        let mut items = vec![p.item()?];
        while p.sym(",") { items.push(p.item()?); }
        if !p.kw("from") { return Err("expected FROM".into()); }
        let table = p.ident()?;
        let filter = if p.kw("where") { Some(p.cond()?) } else { None };
        let mut group_by = vec![];
        if p.kw("group") { if !p.kw("by") { return Err("expected GROUP BY".into()); } group_by.push(p.ident()?); while p.sym(",") { group_by.push(p.ident()?); } }
        let mut order_by = None;
        if p.kw("order") {
            if !p.kw("by") { return Err("expected ORDER BY".into()); }
            let c = match p.t.get(p.p).cloned() { Some(Tok::Id(_)) => { let (it, n) = p.item()?; if let Item::Col(c) = it { c } else { n } } t => return Err(format!("expected ORDER BY column, got {t:?}")) };
            let desc = if p.kw("desc") { true } else { p.kw("asc"); false };
            order_by = Some((c, desc));
        }
        let mut limit = 100;
        if p.kw("limit") { match p.t.get(p.p).cloned() { Some(Tok::Num(n)) => { limit = n as usize; p.p += 1; } t => return Err(format!("expected LIMIT n, got {t:?}")) } }
        if p.p != p.t.len() { return Err(format!("unexpected {:?}", p.t[p.p])); }
        Ok(Query { table, items, filter, group_by, order_by, limit })
    }
}

// ------------------------------------------------------------------ execution
fn col<'a>(t: &'a Table, n: &str) -> Result<&'a Col, String> {
    t.cols.iter().find(|c| c.name.eq_ignore_ascii_case(n)).ok_or_else(|| format!("table {} has no column {n} (columns: {})", t.name, t.cols.iter().map(|c| c.name.as_str()).collect::<Vec<_>>().join(", ")))
}

fn like_re(p: &str) -> String { format!("(?s)^{}$", regex::escape(p).replace('%', ".*").replace('_', ".")) }

/// Filter column-at-a-time over the selection vector.
fn filter(t: &Table, c: &Cond, sel: Vec<u32>) -> Result<Vec<u32>, String> {
    Ok(match c {
        Cond::And(a, b) => { let s = filter(t, a, sel)?; filter(t, b, s)? }
        Cond::Or(a, b) => {
            let x = filter(t, a, sel.clone())?; let y = filter(t, b, sel)?;
            let mut v: Vec<u32> = x.into_iter().chain(y).collect(); v.sort_unstable(); v.dedup(); v
        }
        Cond::Not(a) => { let x = filter(t, a, sel.clone())?; let mut i = 0; sel.into_iter().filter(|r| { while i < x.len() && x[i] < *r { i += 1; } !(i < x.len() && x[i] == *r) }).collect() }
        Cond::Cmp(cn, op, lit) => {
            let column = col(t, cn)?;
            match (&column.data, lit) {
                (ColData::Num(v), Lit::Num(x)) => {
                    let x = *x;
                    let f: fn(f64, f64) -> bool = match op { Op::Eq => |a, b| a == b, Op::Ne => |a, b| a != b, Op::Lt => |a, b| a < b, Op::Le => |a, b| a <= b, Op::Gt => |a, b| a > b, Op::Ge => |a, b| a >= b, _ => return Err(format!("{cn}: ~ / LIKE need a string column")) };
                    sel.into_iter().filter(|&r| f(v[r as usize], x)).collect()
                }
                (ColData::Num(_), Lit::Str(s)) => return Err(format!("{cn} is numeric, got '{s}'")),
                (ColData::Str { codes, dict }, lit) => {
                    let s = match lit { Lit::Str(s) => s.clone(), Lit::Num(n) => n.to_string() };
                    // evaluate the predicate once per dictionary entry, then scan codes
                    let ok: Vec<bool> = match op {
                        Op::Re | Op::Like => { let re = regex::Regex::new(&if *op == Op::Like { like_re(&s) } else { s.clone() }).map_err(|e| e.to_string())?; dict.iter().map(|d| re.is_match(d)).collect() }
                        Op::Eq => dict.iter().map(|d| *d == s).collect(), Op::Ne => dict.iter().map(|d| *d != s).collect(),
                        Op::Lt => dict.iter().map(|d| d.as_str() < s.as_str()).collect(), Op::Le => dict.iter().map(|d| d.as_str() <= s.as_str()).collect(),
                        Op::Gt => dict.iter().map(|d| d.as_str() > s.as_str()).collect(), Op::Ge => dict.iter().map(|d| d.as_str() >= s.as_str()).collect(),
                    };
                    sel.into_iter().filter(|&r| ok[codes[r as usize] as usize]).collect()
                }
            }
        }
    })
}

fn val(c: &Col, r: u32) -> Value {
    match &c.data { ColData::Num(v) => num_json(v[r as usize]), ColData::Str { codes, dict } => json!(dict[codes[r as usize] as usize]) }
}
fn num_json(x: f64) -> Value { let r = (x * 1000.0).round() / 1000.0; if r.fract() == 0.0 && r.abs() < 9e15 { json!(r as i64) } else { json!(r) } }

fn aggregate(a: Agg, c: Option<&Col>, rows: &[u32]) -> Result<Value, String> {
    if a == Agg::Count { return Ok(json!(rows.len())); }
    let c = c.ok_or("aggregate needs a column")?;
    let ColData::Num(v) = &c.data else {
        return match a { Agg::Min | Agg::Max => {
            let it = rows.iter().map(|&r| match &c.data { ColData::Str { codes, dict } => dict[codes[r as usize] as usize].as_str(), _ => "" });
            Ok(json!(if a == Agg::Min { it.min() } else { it.max() }))
        } _ => Err(format!("{} is not numeric", c.name)) };
    };
    if rows.is_empty() { return Ok(Value::Null); }
    let it = rows.iter().map(|&r| v[r as usize]);
    Ok(num_json(match a {
        Agg::Sum => it.sum(), Agg::Avg => it.sum::<f64>() / rows.len() as f64,
        Agg::Min => it.fold(f64::INFINITY, f64::min), Agg::Max => it.fold(f64::NEG_INFINITY, f64::max),
        Agg::P(q) => { let mut x: Vec<f64> = it.collect(); let k = ((x.len() - 1) as f64 * q).round() as usize; x.select_nth_unstable_by(k, |a, b| a.total_cmp(b)); x[k] }
        Agg::Count => unreachable!(),
    }))
}

/// Run a typed query. Result: {columns, rows, scanned, matched, groups?, truncated}.
pub fn run(store: &Store, q: &Query) -> Result<Value, String> {
    let t = store.table(&q.table).ok_or_else(|| format!("unknown table {} (tables: {})", q.table, store.tables.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(", ")))?;
    let mut sel: Vec<u32> = (0..t.rows as u32).collect();
    if let Some(c) = &q.filter { sel = filter(t, c, sel)?; }
    let matched = sel.len();
    let has_agg = q.items.iter().any(|i| matches!(i.0, Item::Agg(..)));
    let mut items = q.items.clone();
    if items.iter().any(|i| i.0 == Item::All) { items = t.cols.iter().map(|c| (Item::Col(c.name.clone()), c.name.clone())).collect(); }
    let columns: Vec<String> = items.iter().map(|i| i.1.clone()).collect();
    let mut out: Vec<Vec<Value>> = vec![];
    let mut groups = None;
    if has_agg || !q.group_by.is_empty() {
        let gcols: Vec<&Col> = q.group_by.iter().map(|g| col(t, g)).collect::<Result<_, _>>()?;
        for (it, _) in &items { if let Item::Col(c) = it { if !q.group_by.iter().any(|g| g.eq_ignore_ascii_case(c)) { return Err(format!("{c} must be in GROUP BY or inside an aggregate")); } } }
        let mut gm: HashMap<Vec<u64>, Vec<u32>> = HashMap::new();
        let mut order: Vec<Vec<u64>> = vec![];
        for &r in &sel {
            let k: Vec<u64> = gcols.iter().map(|c| match &c.data { ColData::Num(v) => v[r as usize].to_bits(), ColData::Str { codes, .. } => codes[r as usize] as u64 }).collect();
            gm.entry(k.clone()).or_insert_with(|| { order.push(k); vec![] }).push(r);
        }
        if gcols.is_empty() && order.is_empty() { order.push(vec![]); gm.insert(vec![], vec![]); }
        groups = Some(order.len());
        for k in &order {
            let rows = &gm[k];
            let mut row = vec![];
            for (it, _) in &items {
                row.push(match it {
                    Item::Col(c) => { let c = col(t, c)?; val(c, rows[0]) }
                    Item::Agg(a, c) => aggregate(*a, c.as_deref().map(|c| col(t, c)).transpose()?, rows)?,
                    Item::All => Value::Null,
                });
            }
            out.push(row);
        }
    } else {
        let cs: Vec<&Col> = items.iter().map(|i| match &i.0 { Item::Col(c) => col(t, c), _ => unreachable!() }).collect::<Result<_, _>>()?;
        // ORDER BY on raw rows: sort the selection vector before materializing
        if let Some((oc, desc)) = &q.order_by {
            let c = col(t, oc)?;
            match &c.data {
                ColData::Num(v) => sel.sort_by(|a, b| { let o = v[*a as usize].total_cmp(&v[*b as usize]); if *desc { o.reverse() } else { o } }),
                ColData::Str { codes, dict } => sel.sort_by(|a, b| { let o = dict[codes[*a as usize] as usize].cmp(&dict[codes[*b as usize] as usize]); if *desc { o.reverse() } else { o } }),
            }
        }
        for &r in sel.iter().take(q.limit) { out.push(cs.iter().map(|c| val(c, r)).collect()); }
    }
    if groups.is_some() {
        if let Some((oc, desc)) = &q.order_by {
            let i = columns.iter().position(|c| c.eq_ignore_ascii_case(oc)).ok_or_else(|| format!("ORDER BY {oc}: not an output column ({})", columns.join(", ")))?;
            out.sort_by(|a, b| {
                let o = match (&a[i], &b[i]) { (Value::Number(x), Value::Number(y)) => x.as_f64().unwrap_or(0.0).total_cmp(&y.as_f64().unwrap_or(0.0)), (x, y) => x.to_string().cmp(&y.to_string()) };
                if *desc { o.reverse() } else { o }
            });
        }
    }
    let total = if groups.is_some() { out.len() } else { matched };
    out.truncate(q.limit);
    Ok(json!({"table": t.name, "columns": columns, "rows": out, "scanned": t.rows, "matched": matched, "groups": groups, "truncated": total > q.limit}))
}

/// `fta-prof query <dir> "<sql>"` / MCP: open (cached) store, parse, run, add timing.
pub fn query_dir(dir: &Path, sql: &str) -> Result<Value, String> {
    let t0 = std::time::Instant::now();
    let (store, hit) = open(dir)?;
    let t_open = t0.elapsed();
    let q = Query::parse(sql)?;
    let t1 = std::time::Instant::now();
    let mut v = run(&store, &q)?;
    v["verdict"] = json!("info");
    v["store"] = json!({"cache_hit": hit, "open_ms": t_open.as_secs_f64() * 1e3, "query_ms": t1.elapsed().as_secs_f64() * 1e3});
    Ok(v)
}

/// Table and column list (for `fta-prof query <dir>` without SQL).
pub fn schema(store: &Store) -> Value {
    json!(store.tables.iter().map(|t| json!({"table": t.name, "rows": t.rows, "columns": t.cols.iter().map(|c| format!("{}:{}", c.name, if matches!(c.data, ColData::Num(_)) { "num" } else { "str" })).collect::<Vec<_>>()})).collect::<Vec<_>>())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fta_prof_model::*;
    fn sess() -> Session {
        let mut s = Session::default();
        for i in 0..1000u64 {
            let name = if i % 4 == 0 { "gemm_big" } else { "elementwise" };
            s.gpu.push(GpuEvent { kind: GpuEventKind::Kernel { name: name.into(), grid: [i as u32 % 7 + 1, 1, 1], block: [128, 1, 1], smem_dyn: 0, regs: 32, graph_node: None }, start_ns: 1000 + i * 100, end_ns: 1000 + i * 100 + if i % 4 == 0 { 80 } else { 10 }, stream: 7, ..Default::default() });
        }
        s.gpu.push(GpuEvent { kind: GpuEventKind::Memcpy { kind: "HtoD Pageable".into(), bytes: 4096 }, start_ns: 500, end_ns: 900, stream: 7, ..Default::default() });
        s.cpu.push(CpuSample { ts_ns: 1000, thread: 1, state: CpuState::Waiting { reason: "gil".into() }, stack: vec![Frame { func: "main".into(), ..Default::default() }, Frame { func: "wait".into(), module: "python".into(), ..Default::default() }] });
        s.findings.push(Finding { id: "gpu-idle".into(), severity: 0.3, ..Default::default() });
        s
    }
    #[test]
    fn group_order_limit() {
        let st = Store::from_session(&sess());
        let q = Query::parse("SELECT name, count(*) AS n, sum(dur_us) AS total, p50(dur_us) FROM gpu WHERE kind = 'kernel' GROUP BY name ORDER BY total DESC LIMIT 5").unwrap();
        let v = run(&st, &q).unwrap();
        assert_eq!(v["rows"][0][0], "gemm_big");
        assert_eq!(v["rows"][0][1], 250);
        assert_eq!(v["rows"][0][2], 20);      // 250 * 0.08 us
        assert_eq!(v["rows"][1][1], 750);
        assert_eq!(v["rows"][0][3], 0.08);
        assert_eq!(v["columns"][3], "p50(dur_us)");
    }
    #[test]
    fn filters_and_raw_rows() {
        let st = Store::from_session(&sess());
        let v = run(&st, &Query::parse("select name, start_us from gpu where name ~ '^gemm' and (grid >= 6 or start_us < 1) order by start_us desc limit 3").unwrap()).unwrap();
        // oracle: the same predicate evaluated row by row on the session
        let s = sess(); let t0 = s.t0();
        let want = s.gpu.iter().filter(|e| matches!(&e.kind, GpuEventKind::Kernel { name, grid, .. } if name.starts_with("gemm") && (grid[0] >= 6 || (e.start_ns - t0) as f64 / 1000.0 < 1.0))).count();
        assert_eq!(v["matched"], want);
        assert_eq!(v["rows"].as_array().unwrap().len(), 3);
        assert!(v["rows"][0][1].as_f64().unwrap() > v["rows"][1][1].as_f64().unwrap());
        let v = run(&st, &Query::parse("select count(*) from gpu where name like 'Memcpy%' and not bytes < 4096").unwrap()).unwrap();
        assert_eq!(v["rows"][0][0], 1);
        let v = run(&st, &Query::parse("select reason, leaf, module from cpu where state = waiting").unwrap()).unwrap();
        assert_eq!(v["rows"][0], json!(["gil", "wait", "python"]));
        assert!(Query::parse("select nope from gpu").map(|q| run(&st, &q)).unwrap().unwrap_err().contains("no column nope"));
        assert!(run(&st, &Query::parse("select name, dur_us from gpu group by name").unwrap()).is_err());
    }
    #[test]
    fn binary_roundtrip() {
        let st = Store::from_session(&sess());
        let mut b = vec![];
        st.write(42, &mut b).unwrap();
        let (k, back) = Store::read(&b).unwrap();
        assert_eq!(k, 42);
        assert_eq!(back, st);
    }
}
