//! Out-of-process CPython frame recovery (py-spy style), pure Rust.
//!
//! CPython 3.13+ places `_Py_DebugOffsets` at the start of `_PyRuntime` (in the `PyRuntime`
//! section — `PyRuntim` on Windows PE, `.PyRuntime` on ELF). It gives the offsets of every field
//! we need, so one reader handles 3.13 and 3.14 without version-specific struct copies.
//! 3.10–3.12 have no debug offsets: like py-spy we carry per-version struct offset tables
//! (`static_offsets`, Windows x64 / LLP64 layouts, measured against the official CPython
//! 3.10/3.11/3.12 builds) and locate `_PyRuntime` through the DLL's export table.
//! Frame chains differ per version: 3.10 walks `PyFrameObject.f_back`, 3.11/3.12 go through
//! `tstate->cframe->current_frame` to `_PyInterpreterFrame`, 3.13+ use `tstate->current_frame`.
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

/// Where the GIL state struct is.
#[derive(Default, Debug, Clone, Copy, PartialEq)]
enum Gil {
    #[default]
    Unknown,
    /// embedded in `_PyRuntime` at this offset (3.10/3.11: `_PyRuntime.ceval.gil`)
    Runtime(u64),
    /// pointer at this offset of `PyInterpreterState` (3.12+: `interp->ceval.gil`)
    InterpPtr(u64),
    /// `_Py_DebugOffsets` (3.13+): `gil_holder`/`gil_locked` are offsets within `PyInterpreterState`
    /// (`offsetof(PyInterpreterState, _gil.last_holder)` …) of the main interpreter
    InterpRel,
}

/// How `PyThreadState` reaches the innermost frame.
#[derive(Default, Debug, Clone, Copy, PartialEq)]
enum Chain {
    /// 3.13+: `tstate->current_frame` is a `_PyInterpreterFrame*`.
    #[default]
    Direct,
    /// 3.11/3.12: `tstate->cframe` (at `ts_current_frame`) → `_PyCFrame.current_frame` (at `cur`).
    CFrame { cur: u64 },
    /// 3.10: `tstate->frame` is a `PyFrameObject*` chained by `f_back`; `f_lasti` is an int
    /// instruction index at `lasti`.
    FrameObject { lasti: u64 },
}

#[derive(Default, Debug, Clone, Copy)]
struct Off {
    chain: Chain,
    /// `fr_owner` is meaningful (3.11+)
    has_owner: bool,
    /// extra bytes between `PyASCIIObject` and the data of a non-ASCII compact str
    uni_compact_extra: u64,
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
    /// 3.14+ free-threaded: `interned` is its own byte and the kind/compact/ascii bitfield is the
    /// next 32-bit word (kind bits 0-2, compact 3, ascii 4) instead of bits 2-4/5/6
    uni_state_split: bool,
    /// where `struct _gil_runtime_state` lives
    gil: Gil,
    gil_holder: u64,
    gil_locked: u64,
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
        let free_threaded = g("free_threaded") != 0;
        let o = Off {
            chain: Chain::Direct,
            has_owner: true,
            uni_compact_extra: 16,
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
            uni_state_split: free_threaded && minor >= 14,
            // free-threaded builds have no GIL to hold
            gil: if free_threaded { Gil::Unknown } else { Gil::InterpRel },
            gil_holder: g("is.gil_holder"),
            gil_locked: g("is.gil_locked"),
        };
        // sanity: offsets must be small
        for v in [o.ts_current_frame, o.co_code_adaptive, o.uni_ascii_size, o.fr_instr_ptr] {
            if v == 0 || v > 0x4000 { return Err(format!("implausible debug offsets (version {version_hex:#x})")); }
        }
        Ok(PyReader { version_hex, runtime, o, code_type: 0, codes: HashMap::new(), tstates: Vec::with_capacity(64) })
    }

    /// CPython 3.10–3.12 (no `_Py_DebugOffsets`): `runtime` = address of the exported
    /// `_PyRuntime`, `version_hex` = `PY_VERSION_HEX` (or `0x030X0000` if only the minor is known).
    /// Fails (retry later) while the runtime has no interpreter yet, or if the layout does not
    /// check out (interpreter ↔ thread-state back pointer).
    pub fn from_table(mem: &dyn Mem, runtime: u64, version_hex: u64) -> Result<Self, String> {
        let minor = (version_hex >> 16) & 0xff;
        let o = static_offsets(minor).ok_or_else(|| format!("CPython 3.{minor}: no offset table (3.10–3.12 tables; 3.13+ use _Py_DebugOffsets)"))?;
        let interp = mem.u64(runtime + o.rt_interp_head).ok_or("cannot read _PyRuntime")?;
        if interp == 0 { return Err("interpreter not initialised yet".into()); }
        let ts = mem.u64(interp + o.interp_threads_head).ok_or("cannot read PyInterpreterState")?;
        if ts != 0 && mem.u64(ts + TS_INTERP) != Some(interp) {
            return Err(format!("CPython 3.{minor} offset table does not match this build (tstate->interp mismatch)"));
        }
        Ok(PyReader { version_hex, runtime, o, code_type: 0, codes: HashMap::new(), tstates: Vec::with_capacity(64) })
    }

    pub fn version(&self) -> String {
        if self.version_hex & 0xffff == 0 && self.o.chain != Chain::Direct {
            return format!("{}.{}", (self.version_hex >> 24) & 0xff, (self.version_hex >> 16) & 0xff);
        }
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
            // PyInterpreterState.next is the first field in every supported version
            interp = mem.u64(interp).unwrap_or(0);
            ni += 1;
        }
        self.tstates.len()
    }

    /// GIL state now: `Some(0)` = unlocked, `Some(tid)` = held by that OS thread (a known
    /// Python thread), `None` = GIL state not readable for this version/build.
    /// (`last_holder` is written by `take_gil`, so while `locked` it is the current holder.)
    pub fn gil_holder(&self, mem: &dyn Mem) -> Option<u32> {
        let base = match self.o.gil {
            Gil::Unknown => return None,
            Gil::Runtime(o) => self.runtime + o,
            Gil::InterpPtr(o) => {
                let interp = mem.u64(self.runtime + self.o.rt_interp_head)?;
                mem.u64(interp + o)?
            }
            Gil::InterpRel => mem.u64(self.runtime + self.o.rt_interp_head)?,
        };
        if base == 0 { return None; }
        let mut b = [0u8; 4];
        if !mem.read(base + self.o.gil_locked, &mut b) { return None; }
        if u32::from_le_bytes(b) & 0xff == 0 { return Some(0); }
        let ts = mem.u64(base + self.o.gil_holder)?;
        Some(self.tstates.iter().find(|t| t.1 == ts).map(|t| t.0).unwrap_or(u32::MAX))
    }

    pub fn gil_supported(&self) -> bool { self.o.gil != Gil::Unknown }

    /// OS thread ids with a Python thread state (as of the last `refresh_threads`).
    pub fn thread_ids(&self) -> Vec<u32> { self.tstates.iter().map(|t| t.0).collect() }

    pub fn has_thread(&self, tid: u32) -> bool { self.tstates.iter().any(|t| t.0 == tid) }

    /// Python frames of OS thread `tid`, leaf first, as (code address, line).
    pub fn stack(&mut self, mem: &dyn Mem, tid: u32, out: &mut Vec<(u64, u32)>) {
        out.clear();
        let Some(&(_, ts)) = self.tstates.iter().find(|t| t.0 == tid) else { return };
        let mut frame = mem.u64(ts + self.o.ts_current_frame).unwrap_or(0);
        if let Chain::CFrame { cur } = self.o.chain {
            frame = if frame != 0 { mem.u64(frame + cur).unwrap_or(0) } else { 0 };
        }
        let mut guard = 0;
        if let Chain::FrameObject { lasti } = self.o.chain {
            while frame != 0 && guard < 512 {
                guard += 1;
                let code = mem.u64(frame + self.o.fr_executable).unwrap_or(0);
                if code != 0 && self.is_code(mem, code) {
                    let li = mem.u32(frame + lasti).unwrap_or(u32::MAX) as i32;
                    let line = self.line_of_310(mem, code, li);
                    out.push((code, line));
                }
                frame = mem.u64(frame + self.o.fr_previous).unwrap_or(0);
            }
            return;
        }
        while frame != 0 && guard < 512 {
            guard += 1;
            let owner = if self.o.has_owner { mem.u8(frame + self.o.fr_owner).unwrap_or(255) } else { 0 };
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

    fn line_of_310(&mut self, mem: &dyn Mem, code: u64, lasti: i32) -> u32 {
        let Some(ci) = self.code_info(mem, code) else { return 0 };
        if lasti < 0 { return ci.firstlineno; }
        line_from_table_310(&ci.linetable, ci.firstlineno as i64, lasti as i64 * 2).unwrap_or(ci.firstlineno as i64).max(0) as u32
    }

    fn read_str(&self, mem: &dyn Mem, obj: u64) -> Option<String> {
        let len = mem.u64(obj + self.o.uni_length)?.min(4096) as usize;
        let (kind, compact, ascii) = if self.o.uni_state_split {
            // `unsigned char interned;` then `unsigned int kind:3, compact:1, ascii:1 ...`: MSVC
            // starts a new 4-byte unit for the bitfields, GCC/Clang pack them into the same unit
            // right after the byte (bit 8)
            #[cfg(windows)]
            let st = mem.u32(obj + self.o.uni_state + 4)?;
            #[cfg(not(windows))]
            let st = mem.u32(obj + self.o.uni_state)? >> 8;
            (st & 7, st & (1 << 3) != 0, st & (1 << 4) != 0)
        } else {
            let st = mem.u32(obj + self.o.uni_state)?;
            ((st >> 2) & 7, st & (1 << 5) != 0, st & (1 << 6) != 0)
        };
        if !compact { return None; }
        let data = obj + self.o.uni_ascii_size + if ascii { 0 } else { self.o.uni_compact_extra };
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

/// `PyThreadState.interp` (3rd pointer after prev/next) — same in 3.10–3.12.
const TS_INTERP: u64 = 16;

/// Per-version offsets for CPython without `_Py_DebugOffsets` (Windows x64 release builds,
/// LLP64: `unsigned long thread_id` is 4 bytes). Values come from the 3.10/3.11/3.12 headers
/// and were checked against the running interpreters (`tests/fixtures/py_offsets_probe.py`).
/// Internal layouts are stable within a minor release (CPython ABI policy).
fn static_offsets(minor: u64) -> Option<Off> {
    if !cfg!(windows) { return None; }
    let common = Off {
        ts_next: 8,
        ob_type: 8,
        tp_name: 24,
        bytes_ob_size: 16,
        bytes_ob_sval: 32,
        uni_state: 32,
        uni_length: 16,
        ..Default::default()
    };
    Some(match minor {
        10 => Off {
            chain: Chain::FrameObject { lasti: 96 },
            has_owner: false,
            uni_compact_extra: 24,
            uni_ascii_size: 48,
            uni_state_split: false,
            gil: Gil::Runtime(352),
            gil_holder: 8,
            gil_locked: 16,
            rt_interp_head: 32,
            interp_threads_head: 8,
            ts_current_frame: 24, // PyThreadState.frame
            ts_native_tid: 176,   // thread_id (== GetCurrentThreadId on Windows)
            fr_previous: 24,      // f_back
            fr_executable: 32,    // f_code
            co_filename: 104,
            co_qualname: 112,     // co_name (no co_qualname before 3.11)
            co_linetable: 120,
            co_firstlineno: 40,
            ..common
        },
        11 => Off {
            chain: Chain::CFrame { cur: 8 },
            gil: Gil::Runtime(360),
            gil_holder: 8,
            gil_locked: 16,
            has_owner: true,
            uni_compact_extra: 24,
            uni_ascii_size: 48,
            uni_state_split: false,
            rt_interp_head: 40,
            interp_threads_head: 16,
            ts_current_frame: 56, // cframe
            ts_native_tid: 152,
            fr_executable: 32,    // f_code
            fr_previous: 48,
            fr_instr_ptr: 56,     // prev_instr
            fr_owner: 69,
            co_filename: 112,
            co_qualname: 128,
            co_linetable: 136,
            co_firstlineno: 72,
            co_code_adaptive: 184,
            ..common
        },
        12 => Off {
            chain: Chain::CFrame { cur: 0 },
            gil: Gil::InterpPtr(384),
            gil_holder: 8,
            gil_locked: 16,
            has_owner: true,
            uni_compact_extra: 16,
            uni_ascii_size: 40,
            uni_state_split: false,
            rt_interp_head: 40,
            interp_threads_head: 72,
            ts_current_frame: 56, // cframe
            ts_native_tid: 136,
            fr_executable: 0,     // f_code
            fr_previous: 8,
            fr_instr_ptr: 56,     // prev_instr
            fr_owner: 70,
            co_filename: 112,
            co_qualname: 128,
            co_linetable: 136,
            co_firstlineno: 68,
            co_code_adaptive: 192,
            ..common
        },
        _ => return None,
    })
}

/// CPython 3.10 `co_linetable` (PEP 626): (byte-offset delta, signed line delta) pairs, line
/// delta -128 = no line. `addr` is a byte offset into `co_code`.
pub fn line_from_table_310(t: &[u8], first: i64, addr: i64) -> Option<i64> {
    let mut line = first;
    let mut start = 0i64;
    for p in t.chunks_exact(2) {
        let end = start + p[0] as i64;
        let ld = p[1] as i8;
        let has = ld != -128;
        if has { line += ld as i64; }
        if addr >= start && addr < end { return if has { Some(line) } else { None }; }
        start = end;
    }
    None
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
    fn linetable_310_pairs() {
        // [0,6): +1 → first+1 ; [6,8): no line ; [8,12): +2 (relative to last real line)
        let t = [6u8, 1, 2, 0x80, 4, 2];
        assert_eq!(line_from_table_310(&t, 10, 0), Some(11));
        assert_eq!(line_from_table_310(&t, 10, 5), Some(11));
        assert_eq!(line_from_table_310(&t, 10, 6), None);
        assert_eq!(line_from_table_310(&t, 10, 9), Some(13));
    }
    #[test]
    fn linetable_short_forms() {
        // entry1: code 13 (no-column), len 2, delta +1 (svarint 2) ; entry2: code 11 (one-line, +1), len 3, 2 col bytes
        let t = [(1 << 7) | (13 << 3) | 1, 2, (1 << 7) | (11 << 3) | 2, 0, 0];
        assert_eq!(line_from_table(&t, 10, 0), Some(11));
        assert_eq!(line_from_table(&t, 10, 1), Some(11));
        assert_eq!(line_from_table(&t, 10, 3), Some(12));
    }
}
