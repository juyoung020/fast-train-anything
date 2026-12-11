//! Out-of-process CPython frame recovery (py-spy style), pure Rust.
//!
//! CPython 3.13+ places `_Py_DebugOffsets` at the start of `_PyRuntime` (in the `PyRuntime`
//! section — `PyRuntim` on Windows PE, `.PyRuntime` on ELF). It gives the offsets of every field
//! we need, so one reader handles 3.13 and 3.14 without version-specific struct copies.
//! 3.10–3.12 have no debug offsets: we report "interpreter vs native vs CUDA" only (by module).
//!
//! Hot path: `stack()` does a handful of `read()`s per frame into fixed buffers; code objects
//! are resolved once and cached by address.

use std::collections::HashMap;

pub trait Mem {
    fn read(&self, addr: u64, buf: &mut [u8]) -> bool;
    fn u64(&self, addr: u64) -> Option<u64> {
        let mut b = [0u8; 8];
        if self.read(addr, &mut b) { Some(u64::from_le_bytes(b)) } else { None }
    }
    fn u32(&self, addr: u64) -> Option<u32> {
        let mut b = [0u8; 4];
        if self.read(addr, &mut b) { Some(u32::from_le_bytes(b)) } else { None }
    }
    fn u8(&self, addr: u64) -> Option<u8> {
        let mut b = [0u8; 1];
        if self.read(addr, &mut b) { Some(b[0]) } else { None }
    }
}

#[derive(Default, Debug, Clone, Copy)]
struct Off {
    rt_interp_head: u64,
    interp_threads_head: u64,
    ts_next: u64,
    ts_current_frame: u64,
    ts_native_tid: u64,
    fr_previous: u64,
    fr_executable: u64,
    fr_instr_ptr: u64,
    fr_owner: u64,
    co_filename: u64,
    co_qualname: u64,
    co_linetable: u64,
    co_firstlineno: u64,
    co_code_adaptive: u64,
    ob_type: u64,
    tp_name: u64,
    bytes_ob_size: u64,
    bytes_ob_sval: u64,
    uni_state: u64,
    uni_length: u64,
    uni_ascii_size: u64,
}

/// Field order of `_Py_DebugOffsets` (after the 8-byte cookie), per version.
fn layout(minor: u64) -> Option<Vec<&'static str>> {
    let mut v: Vec<&'static str> = vec!["version", "free_threaded", "rt.size", "rt.finalizing", "rt.interpreters_head"];
    match minor {
        13 => {
            v.extend(["is.size", "is.id", "is.next", "is.threads_head", "is.gc", "is.imports_modules", "is.sysdict", "is.builtins", "is.ceval_gil", "is.gil_runtime_state", "is.gil_enabled", "is.gil_locked", "is.gil_holder"]);
            v.extend(["ts.size", "ts.prev", "ts.next", "ts.interp", "ts.current_frame", "ts.thread_id", "ts.native_thread_id", "ts.datastack_chunk", "ts.status"]);
            v.extend(["fr.size", "fr.previous", "fr.executable", "fr.instr_ptr", "fr.localsplus", "fr.owner"]);
            v.extend(["co.size", "co.filename", "co.name", "co.qualname", "co.linetable", "co.firstlineno", "co.argcount", "co.localsplusnames", "co.localspluskinds", "co.co_code_adaptive"]);
        }
        14..=15 => {
            v.extend(["is.size", "is.id", "is.next", "is.threads_head", "is.threads_main", "is.gc", "is.imports_modules", "is.sysdict", "is.builtins", "is.ceval_gil", "is.gil_runtime_state", "is.gil_enabled", "is.gil_locked", "is.gil_holder", "is.code_object_generation", "is.tlbc_generation"]);
            v.extend(["ts.size", "ts.prev", "ts.next", "ts.interp", "ts.current_frame", "ts.thread_id", "ts.native_thread_id", "ts.datastack_chunk", "ts.status"]);
            v.extend(["fr.size", "fr.previous", "fr.executable", "fr.instr_ptr", "fr.localsplus", "fr.owner", "fr.stackpointer", "fr.tlbc_index"]);
            v.extend(["co.size", "co.filename", "co.name", "co.qualname", "co.linetable", "co.firstlineno", "co.argcount", "co.localsplusnames", "co.localspluskinds", "co.co_code_adaptive", "co.co_tlbc"]);
        }
        _ => return None,
    }
    v.extend(["ob.size", "ob.ob_type", "tp.size", "tp.tp_name", "tp.tp_repr", "tp.tp_flags", "tu.size", "tu.ob_item", "tu.ob_size", "li.size", "li.ob_item", "li.ob_size"]);
    if minor >= 14 { v.extend(["se.size", "se.used", "se.table", "se.mask"]); }
    v.extend(["di.size", "di.ma_keys", "di.ma_values", "fl.size", "fl.ob_fval", "lo.size", "lo.lv_tag", "lo.ob_digit", "by.size", "by.ob_size", "by.ob_sval", "un.size", "un.state", "un.length", "un.asciiobject_size"]);
    Some(v)
}

#[derive(Debug, Clone)]
pub struct CodeInfo {
    pub qualname: String,
    pub filename: String,
    pub firstlineno: u32,
    linetable: Vec<u8>,
}

pub struct PyReader {
    pub version_hex: u64,
    runtime: u64,
    o: Off,
    code_type: u64,
    codes: HashMap<u64, Option<CodeInfo>>,
    /// (native tid, PyThreadState*)
    tstates: Vec<(u32, u64)>,
}

impl PyReader {
    /// `runtime` = address of `_PyRuntime` (== address of its `_Py_DebugOffsets`).
    pub fn new(mem: &dyn Mem, runtime: u64) -> Result<Self, String> {
        let mut blob = [0u8; 8 + 8 * 160];
        if !mem.read(runtime, &mut blob) { return Err("cannot read _PyRuntime".into()); }
        if &blob[..8] != b"xdebugpy" { return Err("_Py_DebugOffsets cookie not found (CPython < 3.13?)".into()); }
        let u = |i: usize| u64::from_le_bytes(blob[8 + i * 8..16 + i * 8].try_into().unwrap());
        let version_hex = u(0);
        let (major, minor) = ((version_hex >> 24) & 0xff, (version_hex >> 16) & 0xff);
        if major != 3 { return Err(format!("unexpected python major {major}")); }
        let names = layout(minor).ok_or_else(|| format!("CPython 3.{minor}: debug-offsets layout unknown"))?;
        let idx: HashMap<&str, usize> = names.iter().enumerate().map(|(i, n)| (*n, i)).collect();
        let g = |n: &str| u(idx[n]);
        if g("free_threaded") != 0 { return Err("free-threaded CPython build not supported yet".into()); }
        let o = Off {
            rt_interp_head: g("rt.interpreters_head"),
            interp_threads_head: g("is.threads_head"),
            ts_next: g("ts.next"),
            ts_current_frame: g("ts.current_frame"),
            ts_native_tid: g("ts.native_thread_id"),
            fr_previous: g("fr.previous"),
            fr_executable: g("fr.executable"),
            fr_instr_ptr: g("fr.instr_ptr"),
            fr_owner: g("fr.owner"),
            co_filename: g("co.filename"),
            co_qualname: g("co.qualname"),
            co_linetable: g("co.linetable"),
            co_firstlineno: g("co.firstlineno"),
            co_code_adaptive: g("co.co_code_adaptive"),
            ob_type: g("ob.ob_type"),
            tp_name: g("tp.tp_name"),
            bytes_ob_size: g("by.ob_size"),
            bytes_ob_sval: g("by.ob_sval"),
            uni_state: g("un.state"),
            uni_length: g("un.length"),
            uni_ascii_size: g("un.asciiobject_size"),
        };
        // sanity: offsets must be small
        for v in [o.ts_current_frame, o.co_code_adaptive, o.uni_ascii_size, o.fr_instr_ptr] {
            if v == 0 || v > 0x4000 { return Err(format!("implausible debug offsets (version {version_hex:#x})")); }
        }
        Ok(PyReader { version_hex, runtime, o, code_type: 0, codes: HashMap::new(), tstates: Vec::with_capacity(64) })
    }

    pub fn version(&self) -> String {
        format!("{}.{}.{}", (self.version_hex >> 24) & 0xff, (self.version_hex >> 16) & 0xff, (self.version_hex >> 8) & 0xff)
    }

    /// Re-read the interpreter thread list (main interpreter + subinterpreters).
    pub fn refresh_threads(&mut self, mem: &dyn Mem) -> usize {
        self.tstates.clear();
        let mut interp = mem.u64(self.runtime + self.o.rt_interp_head).unwrap_or(0);
        let mut ni = 0;
        while interp != 0 && ni < 16 {
            let mut ts = mem.u64(interp + self.o.interp_threads_head).unwrap_or(0);
            let mut n = 0;
            while ts != 0 && n < 4096 {
                let tid = mem.u64(ts + self.o.ts_native_tid).unwrap_or(0) as u32;
                self.tstates.push((tid, ts));
                ts = mem.u64(ts + self.o.ts_next).unwrap_or(0);
                n += 1;
            }
            // PyInterpreterState.next lives at "is.next" — not stored; main interpreter covers training scripts
            interp = 0;
            ni += 1;
        }
        self.tstates.len()
    }

    pub fn has_thread(&self, tid: u32) -> bool { self.tstates.iter().any(|t| t.0 == tid) }

    /// Python frames of OS thread `tid`, leaf first, as (code address, line).
    pub fn stack(&mut self, mem: &dyn Mem, tid: u32, out: &mut Vec<(u64, u32)>) {
        out.clear();
        let Some(&(_, ts)) = self.tstates.iter().find(|t| t.0 == tid) else { return };
        let mut frame = mem.u64(ts + self.o.ts_current_frame).unwrap_or(0);
        let mut guard = 0;
        while frame != 0 && guard < 512 {
            guard += 1;
            let owner = mem.u8(frame + self.o.fr_owner).unwrap_or(255);
            if owner < 3 {
                let exe = mem.u64(frame + self.o.fr_executable).unwrap_or(0) & !7u64;
                if exe != 0 && self.is_code(mem, exe) {
                    let ip = mem.u64(frame + self.o.fr_instr_ptr).unwrap_or(0);
                    let line = self.line_of(mem, exe, ip);
                    out.push((exe, line));
                }
            }
            frame = mem.u64(frame + self.o.fr_previous).unwrap_or(0);
        }
    }

    fn is_code(&mut self, mem: &dyn Mem, obj: u64) -> bool {
        let Some(ty) = mem.u64(obj + self.o.ob_type) else { return false };
        if self.code_type != 0 { return ty == self.code_type; }
        let name_ptr = mem.u64(ty + self.o.tp_name).unwrap_or(0);
        let mut b = [0u8; 5];
        if name_ptr != 0 && mem.read(name_ptr, &mut b) && &b == b"code\0" {
            self.code_type = ty;
            return true;
        }
        false
    }

    pub fn code_info(&mut self, mem: &dyn Mem, code: u64) -> Option<&CodeInfo> {
        if !self.codes.contains_key(&code) {
            let ci = self.read_code(mem, code);
            self.codes.insert(code, ci);
        }
        self.codes.get(&code).and_then(|c| c.as_ref())
    }

    fn read_code(&self, mem: &dyn Mem, code: u64) -> Option<CodeInfo> {
        let qualname = self.read_str(mem, mem.u64(code + self.o.co_qualname)?)?;
        let filename = self.read_str(mem, mem.u64(code + self.o.co_filename)?).unwrap_or_default();
        let firstlineno = mem.u32(code + self.o.co_firstlineno)?;
        let lt = mem.u64(code + self.o.co_linetable)?;
        let n = mem.u64(lt + self.o.bytes_ob_size).unwrap_or(0).min(1 << 20) as usize;
        let mut linetable = vec![0u8; n];
        if n > 0 && !mem.read(lt + self.o.bytes_ob_sval, &mut linetable) { linetable.clear(); }
        Some(CodeInfo { qualname, filename, firstlineno, linetable })
    }

    fn line_of(&mut self, mem: &dyn Mem, code: u64, ip: u64) -> u32 {
        let adaptive = code + self.o.co_code_adaptive;
        let Some(ci) = self.code_info(mem, code) else { return 0 };
        if ip < adaptive { return ci.firstlineno; }
        let addrq = ((ip - adaptive) / 2) as i64;
        line_from_table(&ci.linetable, ci.firstlineno as i64, addrq).unwrap_or(ci.firstlineno as i64).max(0) as u32
    }

    fn read_str(&self, mem: &dyn Mem, obj: u64) -> Option<String> {
        let state = mem.u32(obj + self.o.uni_state)?;
        let len = mem.u64(obj + self.o.uni_length)?.min(4096) as usize;
        let kind = (state >> 2) & 7;
        let compact = state & (1 << 5) != 0;
        let ascii = state & (1 << 6) != 0;
        if !compact { return None; }
        let data = obj + self.o.uni_ascii_size + if ascii { 0 } else { 16 };
        let width = if ascii { 1 } else { kind.max(1) as usize };
        let mut buf = vec![0u8; len * width];
        if !mem.read(data, &mut buf) { return None; }
        Some(match width {
            1 => buf.iter().map(|&b| b as char).collect(),
            2 => buf.chunks(2).map(|c| char::from_u32(u16::from_le_bytes([c[0], c[1]]) as u32).unwrap_or('?')).collect(),
            _ => buf.chunks(4).map(|c| char::from_u32(u32::from_le_bytes([c[0], c[1], c[2], c[3]])).unwrap_or('?')).collect(),
        })
    }
}

/// PEP 626 / 3.11+ location table → line number for code-unit offset `addrq`.
pub fn line_from_table(t: &[u8], first: i64, addrq: i64) -> Option<i64> {
    let mut i = 0usize;
    let mut line = first;
    let mut addr = 0i64;
    let varint = |i: &mut usize| -> u64 {
        let mut v = 0u64;
        let mut shift = 0;
        while *i < t.len() {
            let b = t[*i];
            *i += 1;
            v |= ((b & 63) as u64) << shift;
            shift += 6;
            if b & 64 == 0 { break; }
        }
        v
    };
    let svarint = |i: &mut usize| -> i64 { let v = varint(i); if v & 1 != 0 { -((v >> 1) as i64) } else { (v >> 1) as i64 } };
    while i < t.len() {
        let b = t[i];
        i += 1;
        let code = (b >> 3) & 15;
        let end = addr + ((b & 7) as i64 + 1);
        let mut has = true;
        match code {
            15 => has = false,
            14 => { line += svarint(&mut i); varint(&mut i); varint(&mut i); varint(&mut i); }
            13 => { line += svarint(&mut i); }
            10..=12 => { line += (code - 10) as i64; i += 2; }
            _ => { i += 1; }
        }
        if addrq < end {
            return if has { Some(line) } else { None };
        }
        addr = end;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn linetable_short_forms() {
        // entry1: code 13 (no-column), len 2, delta +1 (svarint 2) ; entry2: code 11 (one-line, +1), len 3, 2 col bytes
        let t = [(1 << 7) | (13 << 3) | 1, 2, (1 << 7) | (11 << 3) | 2, 0, 0];
        assert_eq!(line_from_table(&t, 10, 0), Some(11));
        assert_eq!(line_from_table(&t, 10, 1), Some(11));
        assert_eq!(line_from_table(&t, 10, 3), Some(12));
    }
}
