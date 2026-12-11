//! Post-hoc batch symbolization: address -> (function, file, line), off the target's critical path.
//!
//! Own readers: ELF64 (sections, .symtab/.dynsym, RELA for relocatable objects such as CUDA cubins),
//! DWARF `.debug_line` (v2..v5), PE + PDB. PDB function names come from fta-cpu-prof's reader
//! (`fta_cpu_prof::pdb`, also used by its sampler); PDB *line* tables (C13 `DEBUG_S_LINES` +
//! `DEBUG_S_FILECHKSMS` + `/names`) are read here. Requests are sorted and deduplicated per module and
//! resolved by binary search; parsed tables are cached on disk keyed by (path, size, mtime), so a repeat
//! symbolization of the same binaries skips parsing.
//!
//! Address spaces: ELF executables/shared objects use the link-time virtual address; PE files use the RVA;
//! cubins (relocatable, one `.text.<kernel>` section per function) use `(function, offset)` — see
//! [`Symbolizer::resolve_in_function`].
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Sym {
    pub func: String,
    pub file: Option<String>,
    pub line: Option<u32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct FuncEnt { addr: u64, size: u64, name: String, section: u32 }
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
struct Row { section: u32, addr: u64, file: u32, line: u32, end_seq: bool }

/// Parsed, cacheable tables of one binary.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Tables {
    funcs: Vec<FuncEnt>,   // sorted by (section, addr)
    rows: Vec<Row>,        // sorted by (section, addr)
    files: Vec<String>,
    pub format: String,
}

const NO_SEC: u32 = u32::MAX;
const CACHE_VER: u32 = 2;

impl Tables {
    pub fn load(path: &Path) -> Result<Tables, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if data.starts_with(b"\x7fELF") { return elf_tables(&data); }
        if data.starts_with(b"MZ") { return pe_tables(path, &data); }
        Err(format!("{}: not an ELF or PE file", path.display()))
    }
    fn func_at(&self, section: u32, addr: u64) -> Option<&FuncEnt> {
        let i = self.funcs.partition_point(|f| (f.section, f.addr) <= (section, addr));
        let f = self.funcs.get(i.checked_sub(1)?)?;
        (f.section == section && (f.size == 0 || addr < f.addr + f.size)).then_some(f)
    }
    fn line_at(&self, section: u32, addr: u64) -> Option<(Option<String>, u32)> {
        let i = self.rows.partition_point(|r| (r.section, r.addr) <= (section, addr));
        let r = self.rows.get(i.checked_sub(1)?)?;
        if r.section != section || r.end_seq { return None; }
        Some((self.files.get(r.file as usize).cloned(), r.line))
    }
    fn lookup(&self, section: u32, addr: u64) -> Sym {
        let func = self.func_at(section, addr).map(|f| f.name.clone()).unwrap_or_else(|| format!("{addr:#x}"));
        let (file, line) = self.line_at(section, addr).map(|(f, l)| (f, Some(l))).unwrap_or((None, None));
        Sym { func, file, line }
    }
}

/// Batch symbolizer with an in-memory and on-disk table cache.
pub struct Symbolizer {
    mem: HashMap<PathBuf, Option<Tables>>,
    cache_dir: Option<PathBuf>,
    pub stats: SymStats,
}
#[derive(Debug, Default, Clone, Serialize)]
pub struct SymStats { pub parsed: u32, pub cache_hits: u32, pub addresses: u64, pub unique: u64, pub resolved_lines: u64 }

fn default_cache_dir() -> Option<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA").or_else(|| std::env::var_os("XDG_CACHE_HOME")).map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?;
    Some(base.join("fta-prof").join("symcache"))
}

impl Default for Symbolizer { fn default() -> Self { Self::new() } }

impl Symbolizer {
    pub fn new() -> Self { Symbolizer { mem: HashMap::new(), cache_dir: default_cache_dir(), stats: SymStats::default() } }
    pub fn with_cache_dir(dir: Option<PathBuf>) -> Self { Symbolizer { mem: HashMap::new(), cache_dir: dir, stats: SymStats::default() } }

    fn cache_key(path: &Path) -> Option<String> {
        let m = std::fs::metadata(path).ok()?;
        let mt = m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
        let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let s = format!("{CACHE_VER}|{}|{}|{mt}", abs.display(), m.len());
        Some(format!("{:016x}", s.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))))
    }

    pub fn tables(&mut self, path: &Path) -> Option<&Tables> {
        if !self.mem.contains_key(path) {
            let key = Self::cache_key(path);
            let file = self.cache_dir.as_ref().zip(key).map(|(d, k)| d.join(format!("{k}.bin")));
            let cached = file.as_ref().and_then(|f| std::fs::read(f).ok()).and_then(|b| bincode::deserialize::<Tables>(&b).ok());
            let t = match cached {
                Some(t) => { self.stats.cache_hits += 1; Some(t) }
                None => {
                    let t = Tables::load(path).ok();
                    self.stats.parsed += 1;
                    if let (Some(t), Some(f)) = (&t, &file) {
                        if let Some(d) = f.parent() { let _ = std::fs::create_dir_all(d); }
                        if let Ok(b) = bincode::serialize(t) { let _ = std::fs::write(f, b); }
                    }
                    t
                }
            };
            self.mem.insert(path.to_path_buf(), t);
        }
        self.mem.get(path).and_then(|t| t.as_ref())
    }

    /// Resolve many addresses of one module (ELF vaddr / PE RVA). Output order = input order.
    pub fn resolve(&mut self, path: &Path, addrs: &[u64]) -> Vec<Sym> {
        self.stats.addresses += addrs.len() as u64;
        let mut order: Vec<usize> = (0..addrs.len()).collect();
        order.sort_unstable_by_key(|&i| addrs[i]);
        let mut out = vec![Sym::default(); addrs.len()];
        let Some(t) = self.tables(path).cloned() else {
            for (i, a) in addrs.iter().enumerate() { out[i].func = format!("{a:#x}"); }
            return out;
        };
        let mut prev: Option<(u64, Sym)> = None;
        let (mut uniq, mut lines) = (0u64, 0u64);
        for i in order {
            let a = addrs[i];
            let s = match &prev { Some((pa, s)) if *pa == a => s.clone(), _ => { uniq += 1; let s = t.lookup(NO_SEC, a); if s.line.is_some() { lines += 1; } s } };
            prev = Some((a, s.clone()));
            out[i] = s;
        }
        self.stats.unique += uniq;
        self.stats.resolved_lines += lines;
        out
    }

    /// Relocatable objects (CUDA cubins): resolve `offset` bytes into function `func`.
    pub fn resolve_in_function(&mut self, path: &Path, func: &str, offset: u64) -> Sym {
        let Some(t) = self.tables(path) else { return Sym { func: func.into(), ..Default::default() } };
        let Some(f) = t.funcs.iter().find(|f| f.name == func) else { return Sym { func: func.into(), ..Default::default() } };
        let mut s = t.lookup(f.section, f.addr + offset);
        s.func = func.into();
        s
    }
}

// ---------------------------------------------------------------- ELF + DWARF
struct Rd<'a> { d: &'a [u8], p: usize }
impl<'a> Rd<'a> {
    fn new(d: &'a [u8], p: usize) -> Self { Rd { d, p } }
    fn u8(&mut self) -> Option<u8> { let v = *self.d.get(self.p)?; self.p += 1; Some(v) }
    fn n(&mut self, k: usize) -> Option<u64> {
        let b = self.d.get(self.p..self.p + k)?; self.p += k;
        Some(b.iter().rev().fold(0u64, |a, &x| (a << 8) | x as u64))
    }
    fn uleb(&mut self) -> Option<u64> { let (mut r, mut s) = (0u64, 0); loop { let b = self.u8()?; if s < 64 { r |= ((b & 0x7f) as u64) << s; } s += 7; if b & 0x80 == 0 { return Some(r); } } }
    fn sleb(&mut self) -> Option<i64> {
        let (mut r, mut s) = (0i64, 0u32);
        loop { let b = self.u8()?; if s < 64 { r |= ((b & 0x7f) as i64) << s; } s += 7; if b & 0x80 == 0 { if s < 64 && b & 0x40 != 0 { r |= -1i64 << s; } return Some(r); } }
    }
    fn cstr(&mut self) -> Option<&'a str> {
        let s = self.d.get(self.p..)?; let n = s.iter().position(|&b| b == 0)?; self.p += n + 1;
        Some(std::str::from_utf8(&s[..n]).unwrap_or(""))
    }
}
fn cstr_at(d: &[u8], o: usize) -> &str { Rd::new(d, o).cstr().unwrap_or("") }

struct Sec { name: String, ty: u32, off: usize, size: usize, link: u32, info: u32, addr: u64, flags: u64 }

fn elf_sections(d: &[u8]) -> Option<Vec<Sec>> {
    if d.len() < 64 || d[4] != 2 || d[5] != 1 { return None; } // ELF64 little-endian
    let mut r = Rd::new(d, 0x28);
    let shoff = r.n(8)? as usize;
    let mut r = Rd::new(d, 0x3a);
    let (shentsize, shnum, shstrndx) = (r.n(2)? as usize, r.n(2)? as usize, r.n(2)? as usize);
    let mut v = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let mut r = Rd::new(d, shoff + i * shentsize);
        let name = r.n(4)? as usize; let ty = r.n(4)? as u32; let flags = r.n(8)?; let addr = r.n(8)?;
        let off = r.n(8)? as usize; let size = r.n(8)? as usize; let link = r.n(4)? as u32; let info = r.n(4)? as u32;
        v.push(Sec { name: name.to_string(), ty, off, size, link, info, addr, flags });
    }
    let st = v.get(shstrndx).map(|s| (s.off, s.size))?;
    for s in v.iter_mut() { let o: usize = s.name.parse().unwrap_or(0); s.name = cstr_at(d.get(st.0..st.0 + st.1).unwrap_or(&[]), o).to_string(); }
    Some(v)
}

struct ElfSym { name: String, value: u64, size: u64, shndx: u16, ty: u8 }

fn elf_symbols(d: &[u8], secs: &[Sec], sym_sec: usize) -> Vec<ElfSym> {
    let s = &secs[sym_sec];
    let Some(strs) = secs.get(s.link as usize).and_then(|t| d.get(t.off..t.off + t.size)) else { return vec![] };
    let Some(body) = d.get(s.off..s.off + s.size) else { return vec![] };
    body.chunks_exact(24).map(|e| {
        let mut r = Rd::new(e, 0);
        let name = r.n(4).unwrap_or(0) as usize; let info = r.u8().unwrap_or(0); let _other = r.u8(); let shndx = r.n(2).unwrap_or(0) as u16;
        let value = r.n(8).unwrap_or(0); let size = r.n(8).unwrap_or(0);
        ElfSym { name: cstr_at(strs, name).to_string(), value, size, shndx, ty: info & 0xf }
    }).collect()
}

fn elf_tables(d: &[u8]) -> Result<Tables, String> {
    let secs = elf_sections(d).ok_or("bad ELF header")?;
    let et = u16::from_le_bytes([d[16], d[17]]);
    let relocatable = et == 1 || secs.iter().any(|s| s.name.starts_with(".text.") && s.addr == 0 && s.flags & 4 != 0 && secs.iter().filter(|x| x.name.starts_with(".text.")).count() > 1);
    let mut t = Tables { format: if d[18] == 190 { "cubin".into() } else { "elf".into() }, ..Default::default() };
    let symtab = secs.iter().position(|s| s.ty == 2).or_else(|| secs.iter().position(|s| s.ty == 11));
    let syms = symtab.map(|i| elf_symbols(d, &secs, i)).unwrap_or_default();
    for s in &syms {
        if s.ty == 2 && !s.name.is_empty() && s.shndx != 0 && s.shndx < 0xff00 {
            let section = if relocatable { s.shndx as u32 } else { NO_SEC };
            t.funcs.push(FuncEnt { addr: s.value, size: s.size, name: fta_prof_model::demangle::demangle(&s.name), section });
        }
    }
    // cubin kernels are STT_FUNC with their own `.text.<name>` section; keep the mangled name too for lookup
    if relocatable {
        for s in &syms {
            if s.ty == 2 && s.shndx != 0 && s.shndx < 0xff00 && !s.name.is_empty() {
                t.funcs.push(FuncEnt { addr: s.value, size: s.size, name: s.name.clone(), section: s.shndx as u32 });
            }
        }
    }
    t.funcs.sort_by(|a, b| (a.section, a.addr).cmp(&(b.section, b.addr)));
    if let Some(li) = secs.iter().position(|s| s.name == ".debug_line") {
        // relocations against .debug_line: DW_LNE_set_address operand offset -> function section
        let mut rel: HashMap<usize, (u32, i64)> = HashMap::new();
        for s in secs.iter().filter(|s| (s.ty == 4 || s.ty == 9) && s.info as usize == li) {
            let ent = if s.ty == 4 { 24 } else { 16 };
            let rsyms = elf_symbols(d, &secs, s.link as usize);
            for e in d.get(s.off..s.off + s.size).unwrap_or(&[]).chunks_exact(ent) {
                let mut r = Rd::new(e, 0);
                let off = r.n(8).unwrap_or(0) as usize; let info = r.n(8).unwrap_or(0); let add = if ent == 24 { r.n(8).unwrap_or(0) as i64 } else { 0 };
                if let Some(sym) = rsyms.get((info >> 32) as usize) { rel.insert(off, (sym.shndx as u32, sym.value as i64 + add)); }
            }
        }
        let line_str = secs.iter().find(|s| s.name == ".debug_line_str").and_then(|s| d.get(s.off..s.off + s.size)).unwrap_or(&[]);
        let strs = secs.iter().find(|s| s.name == ".debug_str").and_then(|s| d.get(s.off..s.off + s.size)).unwrap_or(&[]);
        let s = &secs[li];
        if let Some(body) = d.get(s.off..s.off + s.size) {
            parse_debug_line(body, line_str, strs, if relocatable { Some(&rel) } else { None }, &mut t);
        }
    }
    t.rows.sort_by(|a, b| (a.section, a.addr).cmp(&(b.section, b.addr)).then(b.end_seq.cmp(&a.end_seq)));
    Ok(t)
}

fn read_form(r: &mut Rd, form: u64, off64: bool, line_str: &[u8], strs: &[u8]) -> Option<(Option<String>, u64)> {
    let ofs = |r: &mut Rd| r.n(if off64 { 8 } else { 4 });
    Some(match form {
        0x08 => (Some(r.cstr()?.to_string()), 0),                                 // string
        0x1f => { let o = ofs(r)? as usize; (Some(cstr_at(line_str, o).to_string()), 0) } // line_strp
        0x0e => { let o = ofs(r)? as usize; (Some(cstr_at(strs, o).to_string()), 0) }     // strp
        0x0f => (None, r.uleb()?), 0x0b => (None, r.n(1)?), 0x05 => (None, r.n(2)?), 0x06 => (None, r.n(4)?), 0x07 => (None, r.n(8)?),
        0x1e => { r.p += 16; (None, 0) }                                          // data16 (MD5)
        0x09 => { let n = r.uleb()? as usize; r.p += n; (None, 0) }               // block
        _ => return None,
    })
}

/// DWARF line programs v2..v5 -> rows. `rel`: relocations (relocatable objects) mapping the offset of a
/// DW_LNE_set_address operand to (section, value); without it addresses are absolute.
fn parse_debug_line(d: &[u8], line_str: &[u8], strs: &[u8], rel: Option<&HashMap<usize, (u32, i64)>>, t: &mut Tables) {
    let mut p = 0usize;
    while p + 4 <= d.len() {
        let mut r = Rd::new(d, p);
        let mut len = r.n(4).unwrap_or(0);
        let off64 = len == 0xffff_ffff;
        if off64 { len = r.n(8).unwrap_or(0); }
        let unit_end = r.p + len as usize;
        if len == 0 || unit_end > d.len() { break; }
        let ver = r.n(2).unwrap_or(0);
        let mut addr_size = 8u64;
        if ver >= 5 { addr_size = r.n(1).unwrap_or(8); let _seg = r.n(1); }
        let hlen = r.n(if off64 { 8 } else { 4 }).unwrap_or(0) as usize;
        let prog = r.p + hlen;
        let min_inst = r.n(1).unwrap_or(1).max(1);
        if ver >= 4 { let _max_ops = r.n(1); }
        let default_stmt = r.n(1).unwrap_or(1);
        let _ = default_stmt;
        let line_base = r.u8().unwrap_or(0) as i8 as i64;
        let line_range = r.n(1).unwrap_or(1).max(1);
        let opcode_base = r.n(1).unwrap_or(1);
        let mut std_lens = vec![0u64; opcode_base as usize];
        for i in 1..opcode_base as usize { std_lens[i] = r.n(1).unwrap_or(0); }
        let mut dirs: Vec<String> = vec![];
        let mut files: Vec<(String, u64)> = vec![];
        if ver >= 5 {
            for pass in 0..2 {
                let nfmt = r.n(1).unwrap_or(0);
                let fmts: Vec<(u64, u64)> = (0..nfmt).map(|_| (r.uleb().unwrap_or(0), r.uleb().unwrap_or(0))).collect();
                let cnt = r.uleb().unwrap_or(0);
                for _ in 0..cnt {
                    let (mut name, mut dir) = (String::new(), 0u64);
                    for &(ct, form) in &fmts {
                        let Some((s, v)) = read_form(&mut r, form, off64, line_str, strs) else { break };
                        if ct == 1 { name = s.unwrap_or_default(); } else if ct == 2 { dir = v; }
                    }
                    if pass == 0 { dirs.push(name); } else { files.push((name, dir)); }
                }
            }
        } else {
            dirs.push(String::new());
            while let Some(s) = r.cstr() { if s.is_empty() { break; } dirs.push(s.to_string()); }
            files.push((String::new(), 0));
            while let Some(s) = r.cstr() {
                if s.is_empty() { break; }
                let dir = r.uleb().unwrap_or(0); r.uleb(); r.uleb();
                files.push((s.to_string(), dir));
            }
        }
        let base = t.files.len() as u32;
        for (n, di) in &files {
            let full = if n.starts_with('/') || n.contains(":\\") || n.contains(":/") { n.clone() } else {
                match dirs.get(*di as usize).filter(|d| !d.is_empty()) { Some(d) => format!("{}{}{}", d.trim_end_matches(['/', '\\']), if d.contains('\\') { "\\" } else { "/" }, n), None => n.clone() }
            };
            t.files.push(full.replace("\\\\", "\\"));
        }
        // state machine
        let mut r = Rd::new(&d[..unit_end], prog);
        let (mut addr, mut file, mut line, sec0) = (0u64, 1u64, 1i64, NO_SEC);
        let reset_sec = if rel.is_some() { 0 } else { NO_SEC };
        let mut sec = if rel.is_some() { reset_sec } else { sec0 };
        while r.p < unit_end {
            let Some(op) = r.u8() else { break };
            let op = op as u64;
            let emit = |addr: u64, file: u64, line: i64, sec: u32, end: bool, t: &mut Tables| {
                t.rows.push(Row { section: sec, addr, file: base + file.min(files.len().saturating_sub(1) as u64) as u32, line: line.max(0) as u32, end_seq: end });
            };
            if op >= opcode_base {
                let adj = op - opcode_base;
                addr += (adj / line_range) * min_inst;
                line += line_base + (adj % line_range) as i64;
                emit(addr, file, line, sec, false, t);
            } else if op == 0 {
                let Some(n) = r.uleb() else { break };
                let start = r.p;
                let sub = r.u8().unwrap_or(0);
                match sub {
                    1 => { emit(addr, file, line, sec, true, t); addr = 0; file = 1; line = 1; sec = reset_sec; }
                    2 => {
                        let at = r.p;
                        let v = r.n(addr_size as usize).unwrap_or(0);
                        match rel.and_then(|m| m.get(&(p_abs(d, at)))) { Some(&(s, val)) => { sec = s; addr = (val + v as i64) as u64; } None => addr = v }
                    }
                    _ => {}
                }
                r.p = start + n as usize;
            } else {
                match op {
                    1 => emit(addr, file, line, sec, false, t),
                    2 => addr += r.uleb().unwrap_or(0) * min_inst,
                    3 => line += r.sleb().unwrap_or(0),
                    4 => file = r.uleb().unwrap_or(1),
                    5 => { r.uleb(); }
                    8 => addr += ((255 - opcode_base) / line_range) * min_inst,
                    9 => addr += r.n(2).unwrap_or(0),
                    _ => for _ in 0..std_lens.get(op as usize).copied().unwrap_or(0) { r.uleb(); },
                }
            }
        }
        p = unit_end;
    }
}
/// Offsets inside the line program are already section offsets (we slice from the section start).
fn p_abs(_d: &[u8], at: usize) -> usize { at }

// ---------------------------------------------------------------- PE + PDB
fn pe_tables(path: &Path, d: &[u8]) -> Result<Tables, String> {
    use fta_cpu_prof::pe;
    let img = pe::FileImage::open(&path.to_string_lossy(), 0).ok_or("bad PE")?;
    let info = pe::read_pe(&img, 0).ok_or("bad PE headers")?;
    let secs: Vec<u32> = info.sections.iter().map(|s| s.va).collect();
    let mut t = Tables { format: "pe".into(), ..Default::default() };
    let mut cands: Vec<PathBuf> = vec![];
    if let Some(p) = pe::read_pdb_path(&img, 0, &info) { cands.push(PathBuf::from(&p)); if let Some(n) = Path::new(&p).file_name() { cands.push(path.with_file_name(n)); } }
    cands.push(path.with_extension("pdb"));
    let pdb = cands.iter().find_map(|c| std::fs::read(c).ok());
    if let Some(pdb) = &pdb {
        if let Some(fs) = fta_cpu_prof::pdb::load_functions(pdb, &secs) {
            t.funcs = fs.into_iter().map(|f| FuncEnt { addr: f.rva as u64, size: f.size as u64, name: fta_prof_model::demangle::demangle(&f.name), section: NO_SEC }).collect();
        }
        pdb_lines(pdb, &secs, &mut t);
    }
    if t.funcs.is_empty() {
        t.funcs = pe::read_exports(&img, 0, &info).into_iter().map(|(rva, name)| FuncEnt { addr: rva as u64, size: 0, name, section: NO_SEC }).collect();
    }
    let _ = d;
    t.funcs.sort_by(|a, b| a.addr.cmp(&b.addr).then(b.size.cmp(&a.size)));
    t.funcs.dedup_by_key(|f| f.addr);
    t.rows.sort_by(|a, b| a.addr.cmp(&b.addr).then(b.end_seq.cmp(&a.end_seq)));
    Ok(t)
}

struct Msf<'a> { d: &'a [u8], bs: usize, streams: Vec<(usize, Vec<u32>)> }
fn le32(d: &[u8], o: usize) -> Option<u32> { d.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())) }
fn le16(d: &[u8], o: usize) -> Option<u16> { d.get(o..o + 2).map(|b| u16::from_le_bytes([b[0], b[1]])) }
impl<'a> Msf<'a> {
    fn open(d: &'a [u8]) -> Option<Self> {
        if !d.starts_with(b"Microsoft C/C++ MSF 7.00\r\n\x1aDS") { return None; }
        let bs = le32(d, 32)? as usize; let ndir = le32(d, 44)? as usize; let map = le32(d, 52)? as usize;
        if bs == 0 { return None; }
        let mut dir = vec![];
        for i in 0..ndir.div_ceil(bs) { let b = le32(d, map * bs + i * 4)? as usize; dir.extend_from_slice(d.get(b * bs..b * bs + bs)?); }
        let n = le32(&dir, 0)? as usize;
        let mut o = 4 + n * 4;
        let mut streams = vec![];
        for i in 0..n {
            let s = le32(&dir, 4 + i * 4)?;
            let sz = if s == u32::MAX { 0 } else { s as usize };
            let blocks: Vec<u32> = (0..sz.div_ceil(bs)).map(|k| le32(&dir, o + k * 4).unwrap_or(0)).collect();
            o += blocks.len() * 4;
            streams.push((sz, blocks));
        }
        Some(Msf { d, bs, streams })
    }
    fn stream(&self, i: usize) -> Option<Vec<u8>> {
        let (sz, bl) = self.streams.get(i)?;
        let mut v = Vec::with_capacity(*sz);
        for &b in bl { v.extend_from_slice(self.d.get(b as usize * self.bs..(b as usize + 1) * self.bs)?); }
        v.truncate(*sz);
        Some(v)
    }
}

/// C13 line tables of every module stream (DEBUG_S_LINES 0xF2, file checksums 0xF4, `/names`).
fn pdb_lines(pdb: &[u8], secs: &[u32], t: &mut Tables) -> Option<()> {
    let msf = Msf::open(pdb)?;
    // /names stream index from the PDB info stream's named-stream map
    let info = msf.stream(1)?;
    let names_idx = (|| {
        let slen = le32(&info, 28)? as usize; let sbuf = info.get(32..32 + slen)?;
        let mut o = 32 + slen;
        let size = le32(&info, o)? as usize; let _cap = le32(&info, o + 4)?; o += 8;
        let pw = le32(&info, o)? as usize; o += 4 + pw * 4;
        let dw = le32(&info, o)? as usize; o += 4 + dw * 4;
        for _ in 0..size { let k = le32(&info, o)? as usize; let v = le32(&info, o + 4)?; o += 8; if cstr_at(sbuf, k) == "/names" { return Some(v as usize); } }
        None
    })()?;
    let names = msf.stream(names_idx)?;
    let nbuf_len = le32(&names, 8)? as usize;
    let nbuf = names.get(12..12 + nbuf_len)?;
    let dbi = msf.stream(3)?;
    let modi_size = le32(&dbi, 24)? as usize;
    let mut o = 64;
    let mut file_ids: HashMap<String, u32> = HashMap::new();
    while o + 64 <= (64 + modi_size).min(dbi.len()) {
        let stream = le16(&dbi, o + 34)?; let sym = le32(&dbi, o + 36)? as usize; let c11 = le32(&dbi, o + 40)? as usize; let c13 = le32(&dbi, o + 44)? as usize;
        let mut p = o + 64;
        for _ in 0..2 { while p < dbi.len() && dbi[p] != 0 { p += 1; } p += 1; }
        o = (p + 3) & !3;
        if stream == u16::MAX || c13 == 0 { continue; }
        let Some(ms) = msf.stream(stream as usize) else { continue };
        let Some(c) = ms.get(sym + c11..sym + c11 + c13) else { continue };
        // pass 1: checksums (file id = offset in this subsection) -> name
        let mut chk: HashMap<u32, String> = HashMap::new();
        let mut q = 0;
        while q + 8 <= c.len() {
            let (ty, len) = (le32(c, q)?, le32(c, q + 4)? as usize);
            if ty == 0xF4 {
                let b = c.get(q + 8..q + 8 + len)?; let mut k = 0;
                while k + 6 <= b.len() { let n = le32(b, k)? as usize; let cb = b[k + 4] as usize; chk.insert(k as u32, cstr_at(nbuf, n).to_string()); k = (k + 6 + cb + 3) & !3; }
            }
            q = (q + 8 + len + 3) & !3;
        }
        let mut q = 0;
        while q + 8 <= c.len() {
            let (ty, len) = (le32(c, q)?, le32(c, q + 4)? as usize);
            if ty == 0xF2 {
                let b = c.get(q + 8..q + 8 + len)?;
                let (off, seg, flags, cb) = (le32(b, 0)?, le16(b, 4)?, le16(b, 6)?, le32(b, 8)?);
                let base = secs.get((seg as usize).wrapping_sub(1)).map(|v| v + off);
                let mut k = 12;
                while let (Some(base), true) = (base, k + 12 <= b.len()) {
                    let (fid, n, blen) = (le32(b, k)?, le32(b, k + 4)? as usize, le32(b, k + 8)? as usize);
                    let name = chk.get(&fid).cloned().unwrap_or_default();
                    let nf = t.files.len() as u32;
                    let fi = *file_ids.entry(name.clone()).or_insert_with(|| { t.files.push(name); nf });
                    for j in 0..n {
                        let (lo, lf) = (le32(b, k + 12 + j * 8)?, le32(b, k + 16 + j * 8)?);
                        let line = lf & 0xFFFFFF;
                        if line == 0xFEEFEE || line == 0xF00F00 { continue; } // hidden lines
                        t.rows.push(Row { section: NO_SEC, addr: (base + lo) as u64, file: fi, line, end_seq: false });
                    }
                    t.rows.push(Row { section: NO_SEC, addr: (base + cb) as u64, file: fi, line: 0, end_seq: true });
                    k += blen.max(12);
                }
                let _ = flags;
            }
            q = (q + 8 + len + 3) & !3;
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[inline(never)]
    fn marker_fn(x: u64) -> u64 { std::hint::black_box(x).wrapping_mul(3) }

    #[cfg(windows)]
    #[test]
    fn pe_pdb_names_and_lines_for_this_test_binary() {
        extern "system" { fn GetModuleHandleW(n: *const u16) -> isize; }
        let base = unsafe { GetModuleHandleW(std::ptr::null()) } as u64;
        let f = marker_fn as *const () as u64;
        let exe = std::env::current_exe().unwrap();
        let dir = std::env::temp_dir().join(format!("fta-symcache-{}", std::process::id()));
        let mut s = Symbolizer::with_cache_dir(Some(dir.clone()));
        let t0 = std::time::Instant::now();
        let r = s.resolve(&exe, &[f - base + 4, f - base, 0xdead_0000_0000]);
        let cold = t0.elapsed();
        eprintln!("{:?} {cold:?}", r);
        if r[1].line.is_none() {
            // release test builds without debuginfo carry only public symbols in the PDB: nothing to check
            eprintln!("SKIP: {} has no PDB line tables (build with debuginfo)", exe.display());
            return;
        }
        assert!(r[1].func.ends_with("marker_fn"), "{:?}", r[1]);
        assert!(r[1].file.as_deref().unwrap_or("").ends_with("symbolize.rs"), "{:?}", r[1]);
        let line = r[1].line.unwrap();
        let want = 1 + include_str!("symbolize.rs").lines().position(|l| l.contains("fn marker_fn(x: u64)")).unwrap() as u32;
        assert!(line >= want && line <= want + 1, "line {line} want {want}");
        assert_eq!(s.stats.parsed, 1);
        // second symbolizer: served from the disk cache
        let mut s2 = Symbolizer::with_cache_dir(Some(dir.clone()));
        let t1 = std::time::Instant::now();
        let r2 = s2.resolve(&exe, &[f - base]);
        eprintln!("cold {cold:?} cached {:?}", t1.elapsed());
        assert_eq!(s2.stats.cache_hits, 1);
        assert_eq!(r2[0], r[1]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn dwarf_v2_line_program() {
        // header (v2) + one sequence: set_address 0x1000, line 10 copy, special +0x10 line 11, end at 0x40
        let mut prog: Vec<u8> = vec![];
        prog.extend([0, 9, 2]); prog.extend(0x1000u64.to_le_bytes()); // DW_LNE_set_address
        prog.extend([3, 9, 1]);                                        // advance_line +9 -> 10, copy
        let special = 13 + ((11 - 10) - (-5)) as u8 + 14 * 0x10;       // addr += 0x10, line += 1 (opcode_base 13, base -5, range 14)
        let _ = special;
        prog.extend([2, 0x10, 3, 1, 1]);                               // advance_pc 0x10, advance_line 1, copy
        prog.extend([2, 0x30, 0, 1, 1]);                               // advance_pc 0x30, end_sequence
        let mut hdr: Vec<u8> = vec![1, 1, 0xfb_u8, 14, 13, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1];
        hdr.extend(b"/src\0\0"); hdr.extend(b"a.c\0\x01\0\0\0");
        let mut unit: Vec<u8> = vec![];
        unit.extend(2u16.to_le_bytes()); unit.extend((hdr.len() as u32).to_le_bytes()); unit.extend(&hdr); unit.extend(&prog);
        let mut d = (unit.len() as u32).to_le_bytes().to_vec(); d.extend(unit);
        let mut t = Tables::default();
        parse_debug_line(&d, &[], &[], None, &mut t);
        t.rows.sort_by(|a, b| (a.section, a.addr).cmp(&(b.section, b.addr)));
        assert_eq!(t.line_at(NO_SEC, 0x1008).map(|x| x.1), Some(10));
        assert_eq!(t.line_at(NO_SEC, 0x1010).map(|x| x.1), Some(11));
        assert_eq!(t.line_at(NO_SEC, 0x1010).unwrap().0.as_deref(), Some("/src/a.c"));
        assert_eq!(t.line_at(NO_SEC, 0x1040), None);
    }
}
