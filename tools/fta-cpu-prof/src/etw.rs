//! Windows ETW kernel backend (needs an elevated token). Written directly against the Win32
//! ETW API — `StartTraceW` / `TraceSetInformation` / `OpenTraceW` / `ProcessTrace` /
//! `ControlTraceW` — with our own FFI declarations and fixed-layout parsing of the classic
//! kernel events (no TDH, no ETW crates).
//!
//! Session: a private *system logger* (`EVENT_TRACE_SYSTEM_LOGGER_MODE`, Windows 8+, so it does
//! not collide with WPR's "NT Kernel Logger"), real-time, QPC clock, raw timestamps.
//! Kernel flags: THREAD (start/end → which threads belong to the target), CSWITCH, DISPATCHER
//! (ReadyThread), PROFILE (SampledProfile at `hz`). Kernel stack walks are requested for
//! SampledProfile and CSwitch. PMC counters (cycles / instructions / LLC misses / branch
//! mispredicts, whatever the CPU's profile sources offer) are attached to CSwitch events and
//! the per-CPU deltas are charged to the thread being switched out.
//!
//! The target is never suspended: running samples come from the kernel's own profile
//! interrupt, wait/ready time from exact CSwitch/ReadyThread transitions (synthesised into
//! samples on the `hz` grid so the report has the same shape as the user-mode backend), and
//! CPython frames from a separate memory-only poller (`ReadProcessMemory`) merged by
//! (thread, nearest timestamp).

use crate::classify::OsWait;
use crate::pyframes::PyReader;
use crate::ring::{self, SampleRing};
use crate::symbols::{FrameInfo, FrameTable};
use crate::win::{self, Handle, Modules, ProcMem, Row};
use crate::{should_stop, AllocInfo, Backend, Cfg, Collected, CpuReport, PmuCounters, PythonInfo, Target, WakerInfo};
use std::collections::BTreeMap;
use fta_prof_model as model;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Error prefix for "the session could not be started" (the caller may fall back to user mode).
pub const START_ERR: &str = "ETW session start failed";

// ---------------------------------------------------------------- FFI

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Guid { d1: u32, d2: u16, d3: u16, d4: [u8; 8] }

const fn guid(d1: u32, d2: u16, d3: u16, d4: [u8; 8]) -> Guid { Guid { d1, d2, d3, d4 } }
const PERFINFO_GUID: Guid = guid(0xce1dbfb4, 0x137e, 0x4da6, [0x87, 0xb0, 0x3f, 0x59, 0xaa, 0x10, 0x2c, 0xbc]);
const THREAD_GUID: Guid = guid(0x3d6fa8d1, 0xfe05, 0x11d0, [0x9d, 0xda, 0x00, 0xc0, 0x4f, 0xd7, 0xba, 0x7c]);
const PAGEFAULT_GUID: Guid = guid(0x3d6fa8d3, 0xfe05, 0x11d0, [0x9d, 0xda, 0x00, 0xc0, 0x4f, 0xd7, 0xba, 0x7c]);
const STACKWALK_GUID: Guid = guid(0xdef2fe46, 0x7bd6, 0x4b80, [0xbd, 0x94, 0xf5, 0x7f, 0xe2, 0x0d, 0x0c, 0xe3]);

#[repr(C)]
struct WnodeHeader { buffer_size: u32, provider_id: u32, historical_context: u64, time_stamp: i64, guid: Guid, client_context: u32, flags: u32 }

#[repr(C)]
struct EventTraceProperties {
    wnode: WnodeHeader,
    buffer_size: u32,
    minimum_buffers: u32,
    maximum_buffers: u32,
    maximum_file_size: u32,
    log_file_mode: u32,
    flush_timer: u32,
    enable_flags: u32,
    age_limit: i32,
    number_of_buffers: u32,
    free_buffers: u32,
    events_lost: u32,
    buffers_written: u32,
    log_buffers_lost: u32,
    real_time_buffers_lost: u32,
    logger_thread_id: Handle,
    log_file_name_offset: u32,
    logger_name_offset: u32,
}

/// Properties + room for the logger name and log file name that ETW writes back.
#[repr(C)]
struct PropsBuf { p: EventTraceProperties, names: [u16; 1024] }

#[repr(C)]
struct EventHeader {
    size: u16,
    header_type: u16,
    flags: u16,
    event_property: u16,
    thread_id: u32,
    process_id: u32,
    time_stamp: i64,
    provider_id: Guid,
    id: u16,
    version: u8,
    channel: u8,
    level: u8,
    opcode: u8,
    task: u16,
    keyword: u64,
    processor_time: u64,
    activity_id: Guid,
}

#[repr(C)]
struct EventRecord {
    header: EventHeader,
    processor_number: u8,
    alignment: u8,
    logger_id: u16,
    extended_data_count: u16,
    user_data_length: u16,
    extended_data: *const ExtItem,
    user_data: *const u8,
    user_context: *mut c_void,
}

#[repr(C)]
struct ExtItem { reserved1: u16, ext_type: u16, linkage: u16, data_size: u16, data_ptr: u64 }

type RecordCb = unsafe extern "system" fn(*mut EventRecord);

#[repr(C)]
struct EventTraceLogfileW {
    log_file_name: *mut u16,
    logger_name: *mut u16,
    current_time: i64,
    buffers_read: u32,
    process_trace_mode: u32,
    current_event: [u64; 11],   // EVENT_TRACE (88 bytes)
    logfile_header: [u64; 35],  // TRACE_LOGFILE_HEADER (280 bytes)
    buffer_callback: *mut c_void,
    buffer_size: u32,
    filled: u32,
    events_lost: u32,
    event_record_callback: Option<RecordCb>,
    is_kernel_trace: u32,
    context: *mut c_void,
}

#[repr(C)]
struct ClassicEventId { guid: Guid, ty: u8, reserved: [u8; 7] }

#[repr(C)]
struct TraceProfileInterval { source: u32, interval: u32 }

#[repr(C)]
struct Luid { low: u32, high: i32 }
#[repr(C)]
struct TokenPrivileges { count: u32, luid: Luid, attrs: u32 }

#[link(name = "advapi32")]
extern "system" {
    fn StartTraceW(handle: *mut u64, name: *const u16, props: *mut EventTraceProperties) -> u32;
    fn ControlTraceW(handle: u64, name: *const u16, props: *mut EventTraceProperties, code: u32) -> u32;
    fn TraceSetInformation(handle: u64, class: u32, info: *const c_void, len: u32) -> u32;
    fn TraceQueryInformation(handle: u64, class: u32, info: *mut c_void, len: u32, ret: *mut u32) -> u32;
    fn OpenTraceW(logfile: *mut EventTraceLogfileW) -> u64;
    fn ProcessTrace(handles: *const u64, count: u32, start: *const i64, end: *const i64) -> u32;
    fn CloseTrace(handle: u64) -> u32;
    fn OpenProcessToken(h: Handle, access: u32, tok: *mut Handle) -> i32;
    fn LookupPrivilegeValueW(sys: *const u16, name: *const u16, luid: *mut Luid) -> i32;
    fn AdjustTokenPrivileges(tok: Handle, disable: i32, new: *const TokenPrivileges, len: u32, prev: *mut c_void, ret: *mut u32) -> i32;
}
#[link(name = "ntdll")]
extern "system" {
    fn NtResumeProcess(h: Handle) -> i32;
}

const EVENT_TRACE_CONTROL_STOP: u32 = 1;
const EVENT_TRACE_REAL_TIME_MODE: u32 = 0x100;
const EVENT_TRACE_SYSTEM_LOGGER_MODE: u32 = 0x0200_0000;
const WNODE_FLAG_TRACED_GUID: u32 = 0x0002_0000;
const PROCESS_TRACE_MODE_REAL_TIME: u32 = 0x100;
const PROCESS_TRACE_MODE_RAW_TIMESTAMP: u32 = 0x1000;
const PROCESS_TRACE_MODE_EVENT_RECORD: u32 = 0x1000_0000;
const FLAG_PROCESS: u32 = 0x1;
const FLAG_THREAD: u32 = 0x2;
const FLAG_CSWITCH: u32 = 0x10;
const FLAG_DISPATCHER: u32 = 0x800;
const FLAG_PROFILE: u32 = 0x0100_0000;
const FLAG_VIRTUAL_ALLOC: u32 = 0x0000_4000;
/// mean of the exponential byte interval between allocation samples
pub const ALLOC_MEAN_BYTES: u64 = 256 * 1024;
const INFO_STACK_TRACING: u32 = 3;
const INFO_SAMPLED_PROFILE_INTERVAL: u32 = 5;
const INFO_PROFILE_SOURCE_LIST: u32 = 7;
const INFO_PMC_EVENT_LIST: u32 = 8;
const INFO_PMC_COUNTER_LIST: u32 = 9;
const EXT_TYPE_PMC_COUNTERS: u16 = 8;
const KERNEL_MIN: u64 = 0xFFFF_8000_0000_0000;
const CREATE_SUSPENDED: u32 = 0x4;

fn wide(s: &str) -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() }

fn qpc_freq() -> u64 {
    let mut f = 0i64;
    unsafe { win::QueryPerformanceFrequency(&mut f) };
    f.max(1) as u64
}

fn enable_privilege(name: &str) -> bool {
    unsafe {
        let mut tok: Handle = std::ptr::null_mut();
        if OpenProcessToken(win::GetCurrentProcess(), 0x20 | 0x8, &mut tok) == 0 { return false; }
        let mut luid = Luid { low: 0, high: 0 };
        let n = wide(name);
        let ok = LookupPrivilegeValueW(std::ptr::null(), n.as_ptr(), &mut luid) != 0
            && AdjustTokenPrivileges(tok, 0, &TokenPrivileges { count: 1, luid, attrs: 2 }, 0, std::ptr::null_mut(), std::ptr::null_mut()) != 0;
        win::CloseHandle(tok);
        ok
    }
}

fn new_props(flags: u32, ncpu: u32) -> Box<PropsBuf> {
    let mut b: Box<PropsBuf> = Box::new(unsafe { std::mem::zeroed() });
    b.p.wnode.buffer_size = std::mem::size_of::<PropsBuf>() as u32;
    b.p.wnode.flags = WNODE_FLAG_TRACED_GUID;
    b.p.wnode.client_context = 1; // QPC timestamps (same clock as `qpc_ns`)
    let pid = unsafe { win::GetCurrentProcessId() };
    b.p.wnode.guid = guid(0x6674_6170 ^ pid, 0x7072, 0x6f66, [0x63, 0x70, 0x75, 0x2d, (pid >> 24) as u8, (pid >> 16) as u8, (pid >> 8) as u8, pid as u8]);
    b.p.buffer_size = 256; // KB
    b.p.minimum_buffers = (2 * ncpu).max(16);
    b.p.maximum_buffers = (6 * ncpu).max(64);
    b.p.log_file_mode = EVENT_TRACE_REAL_TIME_MODE | EVENT_TRACE_SYSTEM_LOGGER_MODE;
    b.p.flush_timer = 1;
    b.p.enable_flags = flags;
    b.p.logger_name_offset = std::mem::size_of::<EventTraceProperties>() as u32;
    b
}

/// A started kernel session; stopped on drop.
struct Session { handle: u64, name: Vec<u16>, ncpu: u32, stopped: bool, lost: u32, rt_lost: u32, interval_restore: Option<u32> }

impl Session {
    /// `ControlTraceW(QUERY)`: (buffers written, events lost, real-time buffers lost, enable flags).
    fn query(&self) -> (u32, u32, u32, u32) {
        let mut p = new_props(0, self.ncpu);
        let st = unsafe { ControlTraceW(0, self.name.as_ptr(), &mut p.p, 0) };
        if st != 0 { return (u32::MAX, st, 0, 0); }
        (p.p.buffers_written, p.p.events_lost, p.p.real_time_buffers_lost, p.p.enable_flags)
    }
    fn stop(&mut self) {
        if self.stopped { return; }
        self.stopped = true;
        let mut p = new_props(0, self.ncpu);
        unsafe { ControlTraceW(0, self.name.as_ptr(), &mut p.p, EVENT_TRACE_CONTROL_STOP) };
        self.lost = p.p.events_lost;
        self.rt_lost = p.p.real_time_buffers_lost;
        if let Some(iv) = self.interval_restore.take() {
            let v = TraceProfileInterval { source: 0, interval: iv };
            unsafe { TraceSetInformation(0, INFO_SAMPLED_PROFILE_INTERVAL, &v as *const _ as *const c_void, 8) };
        }
    }
}
impl Drop for Session { fn drop(&mut self) { self.stop(); } }

/// PMC profile sources the CPU offers (name → source id).
fn profile_sources() -> Vec<(String, u32)> {
    let mut buf = vec![0u8; 64 * 1024];
    let mut ret = 0u32;
    if unsafe { TraceQueryInformation(0, INFO_PROFILE_SOURCE_LIST, buf.as_mut_ptr() as *mut c_void, buf.len() as u32, &mut ret) } != 0 { return vec![]; }
    let mut out = vec![];
    let mut off = 0usize;
    loop {
        if off + 24 > buf.len() { break; }
        let next = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
        let src = u32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap());
        let mut name = vec![];
        let mut i = off + 24;
        while i + 1 < buf.len() {
            let c = u16::from_le_bytes([buf[i], buf[i + 1]]);
            if c == 0 { break; }
            name.push(c);
            i += 2;
        }
        out.push((String::from_utf16_lossy(&name), src));
        if next == 0 { break; }
        off += next;
    }
    out
}

/// Which PMC slot is which counter.
#[derive(Default, Clone)]
struct PmcSel { names: Vec<String>, cycles: Option<usize>, instr: Option<usize>, cache: Option<usize>, branch: Option<usize> }

fn start_session(hz: u32, pmu: bool, notes: &mut Vec<String>) -> Result<(Session, PmcSel), String> {
    let ncpu = std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(1);
    enable_privilege("SeSystemProfilePrivilege");
    let name = wide(&format!("fta-cpu-prof-{}", unsafe { win::GetCurrentProcessId() }));
    // a stale session with our name (crashed earlier run): stop it
    let mut p0 = new_props(0, ncpu);
    unsafe { ControlTraceW(0, name.as_ptr(), &mut p0.p, EVENT_TRACE_CONTROL_STOP) };
    let flags = FLAG_PROCESS | FLAG_THREAD | FLAG_CSWITCH | FLAG_DISPATCHER | FLAG_PROFILE | FLAG_VIRTUAL_ALLOC;
    let flags = if std::env::var_os("FTA_ETW_OLD_EVENTS").is_some() { flags & !FLAG_VIRTUAL_ALLOC } else { flags }; // TEMP overhead A/B
    let mut p = new_props(flags, ncpu);
    let mut h = 0u64;
    let st = unsafe { StartTraceW(&mut h, name.as_ptr(), &mut p.p) };
    if st != 0 { return Err(format!("{START_ERR}: StartTraceW = {st} (5 = access denied: not elevated)")); }
    let mut sess = Session { handle: h, name, ncpu, stopped: false, lost: 0, rt_lost: 0, interval_restore: None };

    // kernel stack walks on SampledProfile, CSwitch (switched-in stack), ReadyThread (waker's
    // stack) and VirtualAlloc (allocating stack)
    let ids = [
        ClassicEventId { guid: PERFINFO_GUID, ty: 46, reserved: [0; 7] },
        ClassicEventId { guid: THREAD_GUID, ty: 36, reserved: [0; 7] },
        ClassicEventId { guid: THREAD_GUID, ty: 50, reserved: [0; 7] },
        ClassicEventId { guid: PAGEFAULT_GUID, ty: 98, reserved: [0; 7] },
    ];
    // (measured: dropping the CSwitch or all stack walks did not lower target overhead beyond noise)
    let nids = if std::env::var_os("FTA_ETW_OLD_EVENTS").is_some() { 2 } else { ids.len() }; // TEMP overhead A/B
    let st = unsafe { TraceSetInformation(sess.handle, INFO_STACK_TRACING, ids.as_ptr() as *const c_void, (nids * std::mem::size_of::<ClassicEventId>()) as u32) };
    if st != 0 { notes.push(format!("ETW: stack tracing not enabled (TraceSetInformation = {st}); samples have no stacks")); }

    // sampling interval (global; restored on stop)
    let want = (10_000_000 / hz.max(1)).max(1221);
    let mut cur = TraceProfileInterval { source: 0, interval: 0 };
    let mut ret = 0u32;
    let q = unsafe { TraceQueryInformation(0, INFO_SAMPLED_PROFILE_INTERVAL, &mut cur as *mut _ as *mut c_void, 8, &mut ret) };
    if q != 0 || cur.interval != want {
        let v = TraceProfileInterval { source: 0, interval: want };
        let st = unsafe { TraceSetInformation(0, INFO_SAMPLED_PROFILE_INTERVAL, &v as *const _ as *const c_void, 8) };
        if st == 0 { if q == 0 { sess.interval_restore = Some(cur.interval); } } else { notes.push(format!("ETW: could not set the sampling interval (error {st}); kernel default used")); }
    }

    // PMC counters on CSwitch
    let mut sel = PmcSel::default();
    if pmu {
        let srcs = profile_sources();
        // candidates in preference order (Intel names first, then AMD's)
        let pick = |cands: &[&str]| cands.iter().find_map(|c| srcs.iter().find(|(n, _)| n.eq_ignore_ascii_case(c)).cloned());
        let mut chosen: Vec<(String, u32)> = vec![];
        for (slot, cands) in [(0, &["TotalCycles", "UnhaltedCoreCycles"][..]), (1, &["InstructionRetired", "FRRetiredx86Instructions"][..]), (2, &["LLCMisses", "CacheMisses", "DcacheMisses"][..]), (3, &["BranchMispredictions", "FRRetiredBranchesMispredicted"][..])] {
            if let Some(s) = pick(cands) {
                if chosen.iter().any(|c| c.1 == s.1) { continue; }
                let i = chosen.len();
                chosen.push(s);
                match slot { 0 => sel.cycles = Some(i), 1 => sel.instr = Some(i), 2 => sel.cache = Some(i), _ => sel.branch = Some(i) }
            }
        }
        if chosen.is_empty() {
            notes.push(format!("ETW: no PMC profile sources usable (offered: {:?}) — PMU counters unavailable (VBS/Hyper-V often hides them)", srcs.iter().map(|s| &s.0).collect::<Vec<_>>()));
        } else {
            let list: Vec<u32> = chosen.iter().map(|c| c.1).collect();
            let ev = [ClassicEventId { guid: THREAD_GUID, ty: 36, reserved: [0; 7] }];
            let a = unsafe { TraceSetInformation(sess.handle, INFO_PMC_COUNTER_LIST, list.as_ptr() as *const c_void, (list.len() * 4) as u32) };
            let b = if a == 0 { unsafe { TraceSetInformation(sess.handle, INFO_PMC_EVENT_LIST, ev.as_ptr() as *const c_void, std::mem::size_of_val(&ev) as u32) } } else { a };
            if a != 0 || b != 0 {
                notes.push(format!("ETW: PMC setup failed (counter list = {a}, event list = {b}) for {:?}", chosen.iter().map(|c| &c.0).collect::<Vec<_>>()));
                sel = PmcSel::default();
            } else {
                sel.names = chosen.into_iter().map(|c| c.0).collect();
            }
        }
    }
    Ok((sess, sel))
}

// ---------------------------------------------------------------- consumer state

/// One target-thread state change seen by the kernel.
#[derive(Clone, Copy)]
struct Tr { ts: u64, tid: u32, kind: u8, wait: u8, stack: u32, wk_pid: u32, wk_tid: u32 }
impl Tr {
    fn new(ts: u64, tid: u32, kind: u8, wait: u8) -> Self { Tr { ts, tid, kind, wait, stack: NO_STACK, wk_pid: 0, wk_tid: 0 } }
}
/// awaiting-stack kinds
const AW_SAMPLE: u8 = 0;
const AW_TRANS: u8 = 1;
const AW_ALLOC: u8 = 2;

/// One sampled allocation: `weight` exponential-interval crossings (× mean bytes ≈ bytes).
#[derive(Clone, Copy)]
struct Alloc { ts: u64, tid: u32, stack: u32, weight: u32 }

/// xorshift64* → exponential variate with the given mean
fn exp_draw(state: &mut u64, mean: f64) -> f64 {
    *state ^= *state >> 12; *state ^= *state << 25; *state ^= *state >> 27;
    let u = ((state.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    -u.ln() * mean
}
const TR_IN: u8 = 0;
const TR_OUT_READY: u8 = 1;
const TR_OUT_WAIT: u8 = 2;
const TR_READIED: u8 = 3;

#[derive(Clone, Copy)]
struct Smp { ts: u64, tid: u32, stack: u32, in_kernel: bool }

const NO_STACK: u32 = u32::MAX;

struct Consumer {
    pid: u32,
    tids: HashSet<u32>,
    /// tids found by the controller's snapshots, merged in periodically
    extra: Arc<Mutex<Vec<u32>>>,
    extra_seen: usize,
    samples: Vec<Smp>,
    trans: Vec<Tr>,
    /// user-mode part of each unique stack (leaf first), interned
    stacks: Vec<Box<[u64]>>,
    stack_ids: HashMap<Box<[u64]>, u32>,
    /// per tid: recent events waiting for their StackWalk (ts, AW_* kind, index)
    awaiting: HashMap<u32, [(u64, u8, u32); 3]>,
    allocs: Vec<Alloc>,
    ready_by_ts: HashMap<u64, u32>,
    alloc_events: u64,
    alloc_bytes: u64,
    alloc_next: f64,
    rng: u64,
    cswitch: HashMap<u32, u64>,
    pmc_last: Vec<Option<Vec<u64>>>,
    pmc_tot: Vec<u64>,
    events: u64,
    stack_events: u64,
    scratch: Vec<u64>,
    first_ts: u64,
}

impl Consumer {
    #[inline]
    fn is_target(&mut self, tid: u32) -> bool {
        if tid == 0 { return false; }
        self.tids.contains(&tid)
    }
    fn merge_extra(&mut self) {
        if let Ok(g) = self.extra.try_lock() {
            for &t in &g[self.extra_seen..] { self.tids.insert(t); }
            self.extra_seen = g.len();
        }
    }
    fn expect_stack(&mut self, tid: u32, ts: u64, kind: u8, idx: u32) {
        let e = self.awaiting.entry(tid).or_insert([(0, 0, u32::MAX); 3]);
        e[2] = e[1];
        e[1] = e[0];
        e[0] = (ts, kind, idx);
    }
    fn on_event(&mut self, r: &EventRecord) {
        self.events += 1;
        if self.events & 0x3ff == 0 { self.merge_extra(); }
        let d = unsafe { std::slice::from_raw_parts(r.user_data, r.user_data_length as usize) };
        let u32a = |o: usize| -> u32 { if d.len() >= o + 4 { u32::from_le_bytes(d[o..o + 4].try_into().unwrap()) } else { 0 } };
        let u64a = |o: usize| -> u64 { if d.len() >= o + 8 { u64::from_le_bytes(d[o..o + 8].try_into().unwrap()) } else { 0 } };
        let ts = r.header.time_stamp as u64;
        if self.first_ts == 0 { self.first_ts = ts; }
        let g = r.header.provider_id;
        let op = r.header.opcode;
        if g == STACKWALK_GUID {
            if op != 32 { return; }
            let ets = u64a(0);
            let (spid, tid) = (u32a(8), u32a(12));
            // ReadyThread of a target thread: the stack walk names the readying thread (any process)
            let ready = if self.ready_by_ts.is_empty() { None } else { self.ready_by_ts.remove(&ets) };
            if let Some(ri) = ready {
                let t = &mut self.trans[ri as usize];
                t.wk_pid = spid;
                t.wk_tid = tid;
                if spid != self.pid { return; }
            } else if spid != self.pid { return; }
            self.stack_events += 1;
            let (kind, idx) = match ready {
                Some(ri) => (AW_TRANS, ri),
                None => {
                    let Some(aw) = self.awaiting.get(&tid).copied() else { return };
                    let Some(&(_, kind, idx)) = aw.iter().find(|a| a.0 == ets && a.2 != u32::MAX) else { return };
                    (kind, idx)
                }
            };
            // user frames only, leaf first
            self.scratch.clear();
            let mut i = 16;
            while i + 8 <= d.len() {
                let a = u64::from_le_bytes(d[i..i + 8].try_into().unwrap());
                if a < KERNEL_MIN && a > 0x10000 { self.scratch.push(a); }
                i += 8;
            }
            let id = match self.stack_ids.get(self.scratch.as_slice()) {
                Some(&id) => id,
                None => {
                    let id = self.stacks.len() as u32;
                    let b: Box<[u64]> = self.scratch.clone().into_boxed_slice();
                    self.stacks.push(b.clone());
                    self.stack_ids.insert(b, id);
                    id
                }
            };
            match kind { AW_SAMPLE => self.samples[idx as usize].stack = id, AW_TRANS => self.trans[idx as usize].stack = id, _ => self.allocs[idx as usize].stack = id }
        } else if g == PERFINFO_GUID {
            if op != 46 { return; }
            let tid = u32a(8);
            if !self.is_target(tid) { return; }
            let ip = u64a(0);
            let idx = self.samples.len() as u32;
            self.samples.push(Smp { ts, tid, stack: NO_STACK, in_kernel: ip >= KERNEL_MIN });
            self.expect_stack(tid, ts, AW_SAMPLE, idx);
        } else if g == PAGEFAULT_GUID {
            // VirtualAlloc: BaseAddress, RegionSize, ProcessId, Flags; logged on the allocating thread
            if op != 98 || u32a(16) != self.pid { return; }
            // committed memory only (MEM_COMMIT); address-space reservations are not allocations
            if u32a(20) & 0x1000 == 0 { return; }
            let bytes = u64a(8);
            self.alloc_events += 1;
            self.alloc_bytes += bytes;
            let mut n = 0u32;
            while self.alloc_bytes as f64 >= self.alloc_next {
                n += 1;
                let d = exp_draw(&mut self.rng, ALLOC_MEAN_BYTES as f64);
                self.alloc_next += d;
            }
            if n > 0 {
                let tid = r.header.thread_id;
                let idx = self.allocs.len() as u32;
                self.allocs.push(Alloc { ts, tid, stack: NO_STACK, weight: n });
                self.expect_stack(tid, ts, AW_ALLOC, idx);
            }
        } else if g == THREAD_GUID {
            match op {
                36 => {
                    let (new, old) = (u32a(0), u32a(4));
                    let (old_wait, old_state) = (d.get(12).copied().unwrap_or(0), d.get(14).copied().unwrap_or(0));
                    let cpu = r.processor_number as usize;
                    if !self.pmc_tot.is_empty() {
                        if let Some(v) = pmc_values(r) {
                            if cpu >= self.pmc_last.len() { self.pmc_last.resize(cpu + 1, None); }
                            if let Some(last) = &self.pmc_last[cpu] {
                                if self.tids.contains(&old) {
                                    for (k, t) in self.pmc_tot.iter_mut().enumerate() { *t += v.get(k).copied().unwrap_or(0).wrapping_sub(last.get(k).copied().unwrap_or(0)); }
                                }
                            }
                            self.pmc_last[cpu] = Some(v);
                        }
                    }
                    if self.is_target(old) {
                        let kind = if old_state == 5 { TR_OUT_WAIT } else { TR_OUT_READY };
                        self.trans.push(Tr::new(ts, old, kind, old_wait));
                    }
                    if self.is_target(new) {
                        *self.cswitch.entry(new).or_default() += 1;
                        let idx = self.trans.len() as u32;
                        self.trans.push(Tr::new(ts, new, TR_IN, 0));
                        self.expect_stack(new, ts, AW_TRANS, idx);
                    }
                }
                50 => {
                    let t = u32a(0);
                    if self.is_target(t) {
                        // logged in the readying thread's context; its identity and stack come with
                        // the StackWalk event of the same timestamp (none: idle / DPC → timer)
                        let idx = self.trans.len() as u32;
                        self.trans.push(Tr::new(ts, t, TR_READIED, 0));
                        if self.ready_by_ts.len() > 1 << 16 { self.ready_by_ts.clear(); }
                        self.ready_by_ts.insert(ts, idx);
                    }
                }
                1 | 3 => { if u32a(0) == self.pid { self.tids.insert(u32a(4)); } }
                // thread end: keep the tid — its final CSwitch (PMC delta, last transition) may still follow
                _ => {}
            }
        }
    }
}

fn pmc_values(r: &EventRecord) -> Option<Vec<u64>> {
    for i in 0..r.extended_data_count as usize {
        let it = unsafe { &*r.extended_data.add(i) };
        if it.ext_type == EXT_TYPE_PMC_COUNTERS {
            let n = it.data_size as usize / 8;
            let p = it.data_ptr as *const u64;
            return Some((0..n).map(|k| unsafe { p.add(k).read_unaligned() }).collect());
        }
    }
    None
}

unsafe extern "system" fn on_record(rec: *mut EventRecord) {
    let r = &*rec;
    if r.user_context.is_null() { return; }
    let c = &mut *(r.user_context as *mut Consumer);
    c.on_event(r);
}

// ---------------------------------------------------------------- python poller

struct PyPoll {
    /// (ts_ns, tid, py stack id)
    snaps: Vec<(u64, u32, u32)>,
    stacks: Vec<Box<[(u64, u32)]>>,
    /// (code, line) → (qualname, filename)
    names: HashMap<(u64, u32), (String, String)>,
    /// (ts_ns, GIL holder tid; 0 = unlocked) once per poll, when the GIL state is readable
    gil: Vec<(u64, u32)>,
    gil_supported: bool,
}

fn py_poller(reader: PyReader, h: usize, hz: u32, stop: Arc<AtomicBool>) -> PyPoll {
    let mem = ProcMem(h as Handle);
    let mut r = reader;
    let mut out = PyPoll { snaps: vec![], stacks: vec![], names: HashMap::new(), gil: vec![], gil_supported: r.gil_supported() };
    let mut ids: HashMap<Box<[(u64, u32)]>, u32> = HashMap::new();
    let mut st: Vec<(u64, u32)> = Vec::with_capacity(128);
    let period = Duration::from_nanos(1_000_000_000 / hz.max(1) as u64);
    let mut n = 0u64;
    let mut tids: Vec<u32> = vec![];
    while !stop.load(Ordering::Relaxed) {
        let t = Instant::now();
        if n % 50 == 0 { r.refresh_threads(&mem); tids = r.thread_ids(); }
        n += 1;
        if let Some(h) = r.gil_holder(&mem) { out.gil.push((win::qpc_ns(), h)); }
        for &tid in &tids {
            let ts = win::qpc_ns();
            r.stack(&mem, tid, &mut st);
            if st.is_empty() { continue; }
            for &(code, line) in &st {
                if !out.names.contains_key(&(code, line)) {
                    let v = r.code_info(&mem, code).map(|ci| (ci.qualname.clone(), ci.filename.clone())).unwrap_or_else(|| ("<unknown>".into(), String::new()));
                    out.names.insert((code, line), v);
                }
            }
            let id = match ids.get(st.as_slice()) {
                Some(&i) => i,
                None => { let i = out.stacks.len() as u32; let b: Box<[(u64, u32)]> = st.clone().into_boxed_slice(); out.stacks.push(b.clone()); ids.insert(b, i); i }
            };
            out.snaps.push((ts, tid, id));
        }
        let el = t.elapsed();
        if el < period { std::thread::sleep(period - el); }
    }
    out
}

// ---------------------------------------------------------------- collect

pub fn collect(cfg: &Cfg) -> Result<Collected, String> {
    if !win::is_admin() { return Err(format!("{START_ERR}: not elevated (ETW kernel sessions need administrator)")); }
    let hz = cfg.hz.clamp(10, 4000);
    let cores = std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(1);
    let mut notes = vec![];
    let (mut sess, pmc) = start_session(hz, cfg.pmu, &mut notes)?;

    // target: spawn suspended so no thread is missed, or attach
    let mut child = None;
    let spawned = matches!(cfg.target, Target::Spawn(_));
    let pid = match &cfg.target {
        Target::Attach(p) => *p,
        Target::Spawn(cmd) => {
            if cmd.is_empty() { return Err("empty command".into()); }
            use std::os::windows::process::CommandExt;
            let mut c = std::process::Command::new(&cmd[0]);
            c.args(&cmd[1..]).creation_flags(CREATE_SUSPENDED);
            for (k, v) in &cfg.env { c.env(k, v); }
            let ch = c.spawn().map_err(|e| format!("spawn {:?}: {e}", cmd[0]))?;
            let p = ch.id();
            child = Some(ch);
            p
        }
    };
    let hproc = unsafe { win::OpenProcess(win::PROCESS_QUERY_INFORMATION | win::PROCESS_VM_READ | win::SYNCHRONIZE | 0x0800 /* SUSPEND_RESUME */, 0, pid) };
    if hproc.is_null() {
        if let Some(mut ch) = child { let _ = ch.kill(); }
        return Err(format!("OpenProcess({pid}) failed"));
    }
    let mem = ProcMem(hproc);

    // initial thread set + states
    let mut snap = vec![0u8; 4 << 20];
    let mut rows: Vec<Row> = vec![];
    win::query_snapshot(&mut snap)?;
    let (sys_ready0, pf0, _) = win::parse_snapshot(&snap, pid, &mut rows);
    let initial: Vec<Row> = rows.clone();
    let extra = Arc::new(Mutex::new(Vec::<u32>::new()));
    let mut known: HashSet<u32> = rows.iter().map(|r| r.tid).collect();
    let consumer = Box::new(Consumer {
        pid,
        tids: known.clone(),
        extra: extra.clone(),
        extra_seen: 0,
        samples: Vec::with_capacity(1 << 16),
        trans: Vec::with_capacity(1 << 16),
        stacks: vec![],
        stack_ids: HashMap::new(),
        awaiting: HashMap::new(),
        cswitch: HashMap::new(),
        pmc_last: vec![],
        pmc_tot: vec![0; pmc.names.len()],
        events: 0,
        stack_events: 0,
        scratch: Vec::with_capacity(256),
        first_ts: 0,
        allocs: vec![],
        ready_by_ts: HashMap::new(),
        alloc_events: 0,
        alloc_bytes: 0,
        alloc_next: 0.0,
        rng: 0x9E3779B97F4A7C15 ^ (win::qpc_ns() | 1),
    });
    let mut consumer = consumer;
    { let c = &mut *consumer; let mut st = c.rng; c.alloc_next = exp_draw(&mut st, ALLOC_MEAN_BYTES as f64); c.rng = st; }
    let cptr = Box::into_raw(consumer) as usize;
    let name = sess.name.clone();
    let proc_thread = std::thread::Builder::new().name("fta-cpu-etw".into()).spawn(move || {
        let mut name = name;
        let mut lf: EventTraceLogfileW = unsafe { std::mem::zeroed() };
        lf.logger_name = name.as_mut_ptr();
        lf.process_trace_mode = PROCESS_TRACE_MODE_REAL_TIME | PROCESS_TRACE_MODE_EVENT_RECORD | PROCESS_TRACE_MODE_RAW_TIMESTAMP;
        lf.event_record_callback = Some(on_record);
        lf.context = cptr as *mut c_void;
        let h = unsafe { OpenTraceW(&mut lf) };
        if h == u64::MAX { return Err(format!("OpenTraceW failed ({})", std::io::Error::last_os_error())); }
        // above normal: keep up with the event stream when the target saturates every core
        unsafe { win::SetThreadPriority(win::GetCurrentThread(), 2) };
        let st = unsafe { ProcessTrace(&h, 1, std::ptr::null(), std::ptr::null()) };
        unsafe { CloseTrace(h) };
        Ok(st)
    }).map_err(|e| e.to_string())?;

    // let the consumer attach before the target starts running
    std::thread::sleep(Duration::from_millis(30));
    let t_start = Instant::now();
    let t0_ns = win::qpc_ns();
    let cpu0 = win::self_cpu_ns();
    if child.is_some() { unsafe { NtResumeProcess(hproc) }; }

    let mut mods = Modules { list: vec![], last_refresh: None };
    mods.refresh(hproc);
    // attach: threads already blocked at t0 produce no event until they wake (maybe never during
    // the run); walk each once in user mode — they are not running, so this costs them nothing
    let mut initial_stacks: HashMap<u32, Vec<u64>> = HashMap::new();
    if !spawned {
        let mut buf = vec![0u8; 64 * 1024];
        let (mut out, mut interp) = (Vec::with_capacity(cfg.max_frames), Vec::with_capacity(cfg.max_frames));
        for r in initial.iter().filter(|r| r.state == 5) {
            let h = unsafe { win::OpenThread(win::THREAD_ACCESS, 0, r.tid) };
            if h.is_null() { continue; }
            if win::walk_thread(h, &mem, &mut mods, &mut buf, &mut out, &mut interp, cfg.max_frames).is_some() && !out.is_empty() {
                // stored like ETW stacks: return addresses (the builder subtracts 1 again; same function)
                initial_stacks.insert(r.tid, out.clone());
            }
            unsafe { win::CloseHandle(h) };
        }
    }
    let mut thread_names: HashMap<u32, String> = HashMap::new();
    let mut pyinfo = PythonInfo { reason: "no CPython interpreter module seen".into(), ..Default::default() };
    let py_stop = Arc::new(AtomicBool::new(false));
    let mut py_thread: Option<std::thread::JoinHandle<PyPoll>> = None;
    let mut py_tried = Instant::now() - Duration::from_secs(1);
    let mut last_snap = Instant::now();
    let (mut sys_ready_sum, mut snaps) = (sys_ready0 as u64, 1u64);
    let mut last_pf = pf0;
    let mut exited = false;
    loop {
        if should_stop(cfg) { break; }
        if let Some(d) = cfg.duration { if t_start.elapsed() >= d { break; } }
        if unsafe { win::WaitForSingleObject(hproc, 10) } == 0 { exited = true; break; }
        if mods.last_refresh.map(|t| t.elapsed() > Duration::from_millis(if py_thread.is_none() { 100 } else { 1000 })).unwrap_or(true) { mods.refresh(hproc); }
        if cfg.python && py_thread.is_none() && py_tried.elapsed() > Duration::from_millis(100) {
            py_tried = Instant::now();
            let (r, info) = win::find_python(&mem, &mods);
            pyinfo = info;
            if let Some(r) = r {
                let (h, s) = (hproc as usize, py_stop.clone());
                py_thread = Some(std::thread::Builder::new().name("fta-cpu-py".into()).spawn(move || py_poller(r, h, hz, s)).map_err(|e| e.to_string())?);
            }
        }
        if last_snap.elapsed() > Duration::from_millis(250) {
            last_snap = Instant::now();
            if win::query_snapshot(&mut snap).is_ok() {
                let (sr, pf, found) = win::parse_snapshot(&snap, pid, &mut rows);
                if found {
                    sys_ready_sum += sr as u64;
                    snaps += 1;
                    last_pf = pf;
                    let new: Vec<u32> = rows.iter().map(|r| r.tid).filter(|t| known.insert(*t)).collect();
                    if !new.is_empty() { extra.lock().unwrap().extend(new); }
                    for r in &rows { name_thread(r.tid, &mut thread_names); }
                }
            }
        }
    }
    for r in &initial { name_thread(r.tid, &mut thread_names); }
    let wall_ns = win::qpc_ns() - t0_ns;
    let cpu_run = win::self_cpu_ns().saturating_sub(cpu0);
    py_stop.store(true, Ordering::Relaxed);
    let py = py_thread.map(|t| t.join().ok()).flatten();
    // final page-fault count (process may be gone)
    if !exited && win::query_snapshot(&mut snap).is_ok() {
        let (_, pf, found) = win::parse_snapshot(&snap, pid, &mut rows);
        if found { last_pf = pf; }
    }
    let q = sess.query();
    notes.push(format!("ETW session before stop: buffers written {}, events lost {}, rt buffers lost {}, flags {:#x}", q.0, q.1, q.2, q.3));
    sess.stop();
    let st = proc_thread.join().map_err(|_| "ETW consumer panicked".to_string())?;
    let mut c = unsafe { Box::from_raw(cptr as *mut Consumer) };
    let mut init_sid: HashMap<u32, u32> = HashMap::new();
    for (tid, st) in initial_stacks {
        init_sid.insert(tid, c.stacks.len() as u32);
        c.stacks.push(st.into_boxed_slice());
    }
    c.samples.sort_by_key(|s| s.ts);
    match st {
        Err(e) => return Err(e),
        Ok(0) => {}
        Ok(code) => notes.push(format!("ETW: ProcessTrace returned {code}")),
    }
    mods.refresh(hproc);
    if let Some(mut ch) = child {
        if !exited { let _ = ch.kill(); }
        let _ = ch.wait();
    }

    // ---------------------------------------------------------- build the report
    let freq = qpc_freq();
    let to_ns = |raw: u64| -> u64 { (raw as u128 * 1_000_000_000 / freq as u128) as u64 };
    let t_end_ns = t0_ns + wall_ns;
    let mut ring = SampleRing::new(cfg.max_samples, cfg.max_frames);
    let mut frames = FrameTable::new();
    let kernel_frame = frames.py_id(u64::MAX, 0, || FrameInfo::new("[kernel]".into(), "kernel".into(), None, None, model::Lang::Native));

    // native stack id → leaf-first frame ids, plus index of the first interpreter frame
    let mut native: Vec<Option<(Vec<u32>, Option<usize>)>> = vec![None; c.stacks.len()];
    let mut native_of = |sid: u32, frames: &mut FrameTable| -> (Vec<u32>, Option<usize>) {
        if sid == NO_STACK { return (vec![], None); }
        if let Some(v) = &native[sid as usize] { return v.clone(); }
        let st = &c.stacks[sid as usize];
        let mut ids = Vec::with_capacity(st.len());
        let mut first_interp = None;
        for (i, &a) in st.iter().enumerate().take(cfg.max_frames) {
            let a = if i == 0 { a } else { a - 1 };
            if first_interp.is_none() && mods.find(a).map(|m| mods.list[m].is_interp).unwrap_or(false) { first_interp = Some(i); }
            ids.push(frames.native_id_deferred(a));
        }
        native[sid as usize] = Some((ids.clone(), first_interp));
        (ids, first_interp)
    };
    // python snapshots per tid, sorted by ts
    let mut py_by_tid: HashMap<u32, Vec<(u64, u32)>> = HashMap::new();
    if let Some(p) = &py { for &(ts, tid, id) in &p.snaps { py_by_tid.entry(tid).or_default().push((ts, id)); } }
    let period_ns = 1_000_000_000u64 / hz as u64;
    let near_py = |tid: u32, ts: u64| -> Option<u32> {
        let v = py_by_tid.get(&tid)?;
        let i = v.partition_point(|x| x.0 < ts);
        let mut best: Option<(u64, u32)> = None;
        for j in [i.wrapping_sub(1), i] {
            if let Some(&(t, id)) = v.get(j) {
                let dt = t.abs_diff(ts);
                if dt <= 3 * period_ns && best.map(|b| dt < b.0).unwrap_or(true) { best = Some((dt, id)); }
            }
        }
        best.map(|b| b.1)
    };
    let py_tids: HashSet<u32> = py_by_tid.keys().copied().collect();
    let gil_at = |tid: u32, ts: u64| -> u8 {
        let Some(p) = &py else { return ring::GIL_UNKNOWN };
        if !py_tids.contains(&tid) || p.gil.is_empty() { return ring::GIL_UNKNOWN; }
        let i = p.gil.partition_point(|x| x.0 < ts);
        let best = [i.wrapping_sub(1), i].into_iter().filter_map(|j| p.gil.get(j)).min_by_key(|x| x.0.abs_diff(ts));
        match best { Some(&(t, h)) if t.abs_diff(ts) <= 3 * period_ns => if h == tid { ring::GIL_HELD } else { ring::GIL_NOT_HELD }, _ => ring::GIL_UNKNOWN }
    };
    let mut py_frame_ids: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut ids: Vec<u32> = Vec::with_capacity(cfg.max_frames);
    let mut build = |tid: u32, ts: u64, sid: u32, kernel: bool, frames: &mut FrameTable, ids: &mut Vec<u32>| {
        ids.clear();
        if kernel { ids.push(kernel_frame); }
        let (nat, first_interp) = native_of(sid, frames);
        let pyst = if first_interp.is_some() || nat.is_empty() { near_py(tid, ts) } else { None };
        match (pyst, &py) {
            (Some(pid_), Some(p)) => {
                let cut = first_interp.map(|i| i + 1).unwrap_or(nat.len());
                ids.extend_from_slice(&nat[..cut]);
                let pf = py_frame_ids.entry(pid_).or_insert_with(|| {
                    p.stacks[pid_ as usize].iter().map(|&(code, line)| {
                        let (q, f) = p.names.get(&(code, line)).cloned().unwrap_or_default();
                        frames.py_id(code, line, || FrameInfo::new("python".into(), q, Some(f), Some(line), model::Lang::Python))
                    }).collect()
                });
                for &f in pf.iter() { if ids.len() >= cfg.max_frames { break; } ids.push(f); }
            }
            _ => ids.extend_from_slice(&nat),
        }
    };

    // running samples (kernel profile interrupt)
    let mut last_stack: HashMap<u32, u32> = HashMap::new();
    for s in &c.samples {
        let ts = to_ns(s.ts);
        if ts < t0_ns || ts > t_end_ns { continue; }
        build(s.tid, ts, s.stack, s.in_kernel, &mut frames, &mut ids);
        ring.push(ts, s.tid, ring::ST_RUNNING, 0, &ids);
        ring.annotate_last(gil_at(s.tid, ts), ring::NO_WAKER);
        if s.stack != NO_STACK { last_stack.insert(s.tid, s.stack); }
    }

    // wait / ready intervals → samples on the hz grid
    let mut by_tid: HashMap<u32, Vec<Tr>> = HashMap::new();
    for t in &c.trans { by_tid.entry(t.tid).or_default().push(*t); }
    // real-time buffers arrive per CPU: restore time order per thread (stable: Out before In at equal ts)
    for v in by_tid.values_mut() { v.sort_by_key(|t| t.ts); }
    if std::env::var_os("FTA_ETW_DEBUG").is_some() {
        for (tid, v) in &by_tid {
            let mut k = [0u32; 4];
            let mut wr: std::collections::BTreeMap<u8, u32> = Default::default();
            let mut in_st = 0;
            for t in v { k[t.kind as usize] += 1; if t.kind == TR_OUT_WAIT { *wr.entry(t.wait).or_default() += 1; } if t.kind == TR_IN && t.stack != NO_STACK { in_st += 1; } }
            notes.push(format!("debug tid {tid} ({}): in {} out-ready {} out-wait {} readied {} in-with-stack {in_st} wait reasons {wr:?}", thread_names.get(tid).cloned().unwrap_or_default(), k[0], k[1], k[2], k[3]));
        }
        notes.push(format!("debug profile sources: {:?}", profile_sources()));
        let rd: Vec<&Tr> = c.trans.iter().filter(|t| t.kind == TR_READIED).collect();
        notes.push(format!("debug readied {}: with waker pid {}, same pid {}, with stack {}, sample {:?}", rd.len(), rd.iter().filter(|t| t.wk_pid != 0).count(), rd.iter().filter(|t| t.wk_pid == pid).count(), rd.iter().filter(|t| t.stack != NO_STACK && !c.stacks[t.stack as usize].is_empty()).count(), rd.iter().filter(|t| t.wk_pid == pid).take(5).map(|t| (t.wk_pid, t.wk_tid, t.stack, t.stack != NO_STACK && !c.stacks[t.stack as usize].is_empty())).collect::<Vec<_>>()));
    }
    // a spawned target was created suspended: its first state comes from its first transition
    let init_state: HashMap<u32, (u32, u32)> = initial.iter().map(|r| (r.tid, if spawned { (2, 0) } else { (r.state, r.wait) })).collect();
    // runnable-count sweep on the grid: +1/-1 deltas
    let ngrid = (wall_ns / period_ns + 1) as usize;
    let mut runnable_delta = vec![0i32; ngrid + 1];
    let grid_idx = |ts: u64| -> usize { (ts.saturating_sub(t0_ns) / period_ns) as usize };
    let mut add_runnable = |a: u64, b: u64| {
        let (i, j) = (grid_idx(a.max(t0_ns)).min(ngrid), grid_idx(b.min(t_end_ns)).min(ngrid));
        if j > i { runnable_delta[i] += 1; runnable_delta[j] -= 1; }
    };
    let mut tids_all: HashSet<u32> = by_tid.keys().copied().collect();
    tids_all.extend(init_state.keys().copied());
    let mut wait_stack_fallback = 0u64;
    let mut wakers: Vec<WakerInfo> = vec![];
    let mut waker_ids: HashMap<(u32, u32, u32), u32> = HashMap::new();
    let mut waker_sids: Vec<u32> = vec![];
    // ReadyThread stack walks carry only kernel frames (readying happens under the dispatcher
    // lock), so the waker's user stack is its latest running-sample stack before the wake,
    // at most two sampling periods old
    let mut run_stacks: HashMap<u32, Vec<(u64, u32)>> = HashMap::new();
    for sm in &c.samples { if sm.stack != NO_STACK && !c.stacks[sm.stack as usize].is_empty() { run_stacks.entry(sm.tid).or_default().push((sm.ts, sm.stack)); } }
    let raw_period = freq / hz as u64;
    let waker_stack = |wtid: u32, ts: u64| -> u32 {
        let Some(v) = run_stacks.get(&wtid) else { return NO_STACK };
        let i = v.partition_point(|x| x.0 <= ts);
        match i.checked_sub(1).and_then(|j| v.get(j)) { Some(&(t, sid)) if ts - t <= 2 * raw_period => sid, _ => NO_STACK }
    };
    let mut runq_ns: Vec<u64> = vec![];
    for tid in tids_all {
        let trs = by_tid.remove(&tid).unwrap_or_default();
        // state at t0 from the initial snapshot (threads that never switch keep it all run long)
        let (mut state, mut wait, mut since) = match init_state.get(&tid) {
            Some(&(5, w)) => (ring::ST_WAITING, w as u8, t0_ns),
            Some(&(1 | 3 | 7, _)) => (ring::ST_READY, 0, t0_ns),
            Some(&(2, _)) => (ring::ST_RUNNING, 0, t0_ns),
            _ => (u8::MAX, 0, t0_ns), // unknown until the first transition
        };
        let mut i = 0;
        // ready since (woken or preempted) → run-queue latency at the next switch-in
        let mut ready_at: Option<u64> = None;
        loop {
            let (end, next) = if i < trs.len() { (to_ns(trs[i].ts), Some(trs[i])) } else { (t_end_ns, None) };
            if state != u8::MAX && end > since {
                if state != ring::ST_WAITING { add_runnable(since, end); }
                if state != ring::ST_RUNNING {
                    // stack: the switch-in that ends this interval carries the waiting stack
                    // waiting: the stack is the one the thread resumes with (first switch-in after the wake)
                    let resume = if state == ring::ST_WAITING { trs[i..].iter().find(|t| t.kind == TR_IN).copied() } else { next };
                    let sid = match resume {
                        Some(n) if n.kind == TR_IN && n.stack != NO_STACK => n.stack,
                        _ => match last_stack.get(&tid).or(if since == t0_ns { init_sid.get(&tid) } else { None }) {
                            Some(&s) => { wait_stack_fallback += 1; s }
                            None => init_sid.get(&tid).copied().unwrap_or(NO_STACK),
                        },
                    };
                    let hint = if state == ring::ST_WAITING { os_hint(wait as u32) } else { 0 };
                    // who ended the wait: the ReadyThread that closes this interval
                    let waker = match next {
                        Some(n) if state == ring::ST_WAITING && n.kind == TR_READIED => {
                            // timed waits (Sleep / WrDelayExecution) are readied by the timer DPC
                            let timer = matches!(wait, 4 | 11);
                            let key = if timer { (0, 0, NO_STACK) } else { (n.wk_pid, n.wk_tid, if n.wk_pid == pid { waker_stack(n.wk_tid, n.ts) } else { NO_STACK }) };
                            *waker_ids.entry(key).or_insert_with(|| {
                                wakers.push(WakerInfo { pid: key.0, tid: key.1, frames: vec![] });
                                waker_sids.push(key.2);
                                (wakers.len() - 1) as u32
                            })
                        }
                        _ => ring::NO_WAKER,
                    };
                    let mut g = (since.saturating_sub(t0_ns) + period_ns - 1) / period_ns;
                    loop {
                        let t = t0_ns + g * period_ns;
                        if t >= end || t > t_end_ns { break; }
                        build(tid, t, sid, false, &mut frames, &mut ids);
                        ring.push(t, tid, state, hint, &ids);
                        ring.annotate_last(gil_at(tid, t), waker);
                        g += 1;
                    }
                }
            }
            let Some(n) = next else { break };
            since = end.max(t0_ns);
            let tn = to_ns(n.ts);
            match n.kind {
                TR_IN => {
                    state = ring::ST_RUNNING;
                    if n.stack != NO_STACK { last_stack.insert(tid, n.stack); }
                    if let Some(a) = ready_at.take() { if tn >= t0_ns && tn <= t_end_ns { runq_ns.push(tn - a); } }
                }
                TR_OUT_READY => { state = ring::ST_READY; ready_at = Some(tn); }
                TR_OUT_WAIT => { state = ring::ST_WAITING; wait = n.wait; ready_at = None; }
                _ => { if state == ring::ST_WAITING || state == u8::MAX { state = ring::ST_READY; ready_at = Some(tn); } }
            }
            i += 1;
        }
    }
    // sampled allocations: stacks (native + Python), folded after symbolization
    let mut alloc_stacks: HashMap<Vec<u32>, u64> = HashMap::new();
    for a in &c.allocs {
        let ts = to_ns(a.ts);
        if ts < t0_ns || ts > t_end_ns { continue; }
        build(a.tid, ts, a.stack, false, &mut frames, &mut ids);
        *alloc_stacks.entry(ids.clone()).or_default() += a.weight as u64;
    }
    drop(build);
    for (w, &sid) in wakers.iter_mut().zip(&waker_sids) { if sid != NO_STACK { w.frames = native_of(sid, &mut frames).0; } }
    // samples were appended per thread; order them by time like the user-mode ring
    let ring = sort_ring(ring, cfg.max_frames);

    frames.resolve_pending(|addr| win::symbolize(&mem, &mut mods, addr));
    unsafe { win::CloseHandle(hproc) };

    let mut rep = CpuReport { pid, cores, hz_requested: hz, ..Default::default() };
    rep.backend = Backend {
        name: "windows-etw".into(),
        admin: true,
        reason: "elevated: ETW kernel system-logger session (SampledProfile + CSwitch + ReadyThread with kernel stack walks); target is never suspended".into(),
    };
    let secs = wall_ns as f64 / 1e9;
    rep.wall_ns = wall_ns;
    let running_samples = c.samples.len() as u64;
    rep.ticks = ngrid as u64;
    rep.hz_achieved = hz as f64;
    rep.sampler_ns_per_tick = 0.0;
    let mut run = 0i64;
    let (mut sum, mut over, mut maxr) = (0u64, 0u64, 0u32);
    for d in runnable_delta.iter().take(ngrid) {
        run += *d as i64;
        let r = run.max(0) as u32;
        sum += r as u64;
        if r > cores { over += 1; }
        maxr = maxr.max(r);
    }
    rep.runnable_observations = ngrid as u64;
    rep.oversubscribed_ticks = over;
    rep.max_runnable = maxr;
    rep.mean_runnable = sum as f64 / ngrid.max(1) as f64;
    rep.system_ready_mean = sys_ready_sum as f64 / snaps.max(1) as f64;
    let mut thread_cswitch = HashMap::new();
    for (t, n) in &c.cswitch { thread_cswitch.insert(*t, *n); rep.context_switches += n; }
    rep.context_switch_rate_hz = rep.context_switches as f64 / secs.max(1e-9);
    rep.page_faults = last_pf.wrapping_sub(pf0) as u64;
    rep.page_fault_rate_hz = rep.page_faults as f64 / secs.max(1e-9);
    rep.python = pyinfo;
    // GIL
    match &py {
        Some(p) if p.gil_supported && !p.gil.is_empty() => rep.gil.reason = format!("GIL lock word + last_holder read {} times by the Python poller ({} Hz), matched to samples by nearest time", p.gil.len(), hz),
        Some(_) => rep.gil.reason = "GIL state not readable for this CPython build".into(),
        None => rep.gil.reason = "no CPython interpreter".into(),
    }
    // off-CPU: run-queue latency + wakers
    rep.offcpu.available = true;
    rep.offcpu.reason = "ETW CSwitch + ReadyThread; the readying thread is named by the ReadyThread stack walk (kernel frames only), its user stack is its latest running sample at most 2 sampling periods before the wake; run-queue latency = ready (woken or preempted) → next switch-in".into();
    if !runq_ns.is_empty() {
        runq_ns.sort_unstable();
        let n = runq_ns.len();
        let pct = |q: f64| runq_ns[((n - 1) as f64 * q).round() as usize] as f64 / 1e3;
        rep.offcpu.runq_events = n as u64;
        rep.offcpu.runq_mean_us = runq_ns.iter().sum::<u64>() as f64 / n as f64 / 1e3;
        rep.offcpu.runq_p50_us = pct(0.5);
        rep.offcpu.runq_p99_us = pct(0.99);
        rep.offcpu.runq_max_us = runq_ns[n - 1] as f64 / 1e3;
        let mut h: BTreeMap<u64, u64> = BTreeMap::new();
        for &v in &runq_ns { let us = (v / 1000).max(1); *h.entry(us.next_power_of_two()).or_default() += 1; }
        rep.offcpu.runq_latency_us = h.into_iter().collect();
    }
    // allocations
    rep.alloc = AllocInfo {
        available: true,
        reason: format!("ETW VirtualAlloc(MEM_COMMIT) events of the target (page-granular: large buffers, heap segments, Python arenas; small malloc/HeapAlloc served from existing segments is not seen) sampled at exponential byte intervals, mean {} KiB", ALLOC_MEAN_BYTES / 1024),
        mean_interval_bytes: ALLOC_MEAN_BYTES,
        events: c.alloc_events,
        bytes: c.alloc_bytes,
        sampled: c.allocs.len() as u64,
        folded: {
            let mut v: Vec<(String, u64)> = alloc_stacks.iter().map(|(ids, w)| {
                let k = if ids.is_empty() { "[unknown]".to_string() } else { ids.iter().rev().map(|&id| frames.label(id)).collect::<Vec<_>>().join(";") };
                (k, w * ALLOC_MEAN_BYTES)
            }).collect();
            v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            v
        },
    };
    rep.pmu = if pmc.names.is_empty() {
        PmuCounters { available: false, reason: notes.iter().find(|n| n.contains("PMC")).cloned().unwrap_or_else(|| "PMU disabled (cfg.pmu = false)".into()), ..Default::default() }
    } else {
        let g = |i: Option<usize>| i.map(|i| c.pmc_tot[i]);
        let (cy, ins) = (g(pmc.cycles), g(pmc.instr));
        PmuCounters {
            available: true,
            reason: format!("ETW PMC sources {:?} read on every CSwitch; per-CPU deltas charged to the target thread switched out (counts up to each thread's last switch)", pmc.names),
            cycles: cy,
            instructions: ins,
            cache_misses: g(pmc.cache),
            branch_misses: g(pmc.branch),
            ipc: match (cy, ins) { (Some(c), Some(i)) if c > 0 => Some(i as f64 / c as f64), _ => None },
            ..Default::default()
        }
    };
    crate::hw::fill_derived(&mut rep.pmu, &profile_sources().into_iter().map(|s| s.0).collect::<Vec<_>>());
    rep.notes = notes;
    rep.notes.push(format!("profiler process CPU {:.0} ms over {:.2} s ({:.1}% of one core): ETW consumer (all system events are filtered here) + Python poller", cpu_run as f64 / 1e6, secs, cpu_run as f64 / wall_ns.max(1) as f64 * 100.0));
    rep.notes.push(format!(
        "ETW: {} events, {} target stack walks, {running_samples} running samples, {} target transitions; lost events {} / real-time buffers lost {}; {wait_stack_fallback} wait intervals used the last known stack",
        c.events, c.stack_events, c.trans.len(), sess.lost, sess.rt_lost
    ));
    rep.notes.push(format!("runnable/oversubscription measured on the {hz} Hz grid from exact CSwitch/ReadyThread transitions ({ngrid} grid points)"));
    if let Some(p) = &py { rep.notes.push(format!("python: {} memory-only stack snapshots merged by (thread, nearest time)", p.snaps.len())); }
    Ok(Collected { ring, frames, thread_names, thread_cswitch, report: rep, t0_ns, wakers })
}

fn os_hint(kwait: u32) -> u8 {
    // our own SuspendThread is not involved here, so Suspended is genuine
    match kwait { 5 | 12 => OsWait::Suspended.to_u8(), w => win::os_wait(w).to_u8() }
}

fn name_thread(tid: u32, names: &mut HashMap<u32, String>) {
    if names.contains_key(&tid) { return; }
    unsafe {
        let h = win::OpenThread(0x0800, 0, tid);
        if h.is_null() { return; }
        let mut d: *mut u16 = std::ptr::null_mut();
        if win::GetThreadDescription(h, &mut d) >= 0 && !d.is_null() {
            let mut n = 0;
            while *d.add(n) != 0 && n < 256 { n += 1; }
            let s = String::from_utf16_lossy(std::slice::from_raw_parts(d, n));
            names.insert(tid, s);
            win::LocalFree(d as *mut c_void);
        }
        win::CloseHandle(h);
    }
}

/// Rebuild a ring in timestamp order (exactly sized).
fn sort_ring(r: SampleRing, max_frames: usize) -> SampleRing {
    let mut idx: Vec<&ring::RawSample> = r.iter().collect();
    idx.sort_by_key(|s| (s.ts_ns, s.tid));
    let mut out = SampleRing::new(idx.len(), max_frames);
    for s in idx { out.push(s.ts_ns, s.tid, s.state, s.wait, r.frames(s)); out.annotate_last(s.gil, s.waker); }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ffi_layouts_match_win64() {
        assert_eq!(std::mem::size_of::<EventTraceProperties>(), 120);
        assert_eq!(std::mem::size_of::<EventHeader>(), 80);
        assert_eq!(std::mem::size_of::<EventRecord>(), 112);
        assert_eq!(std::mem::size_of::<EventTraceLogfileW>(), 448);
        assert_eq!(std::mem::offset_of!(EventTraceLogfileW, event_record_callback), 424);
        assert_eq!(std::mem::offset_of!(EventTraceLogfileW, context), 440);
        assert_eq!(std::mem::size_of::<ClassicEventId>(), 24);
        assert_eq!(std::mem::size_of::<ExtItem>(), 16);
    }
}
