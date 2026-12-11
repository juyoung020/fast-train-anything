//! Windows backend — user-mode sampler (no admin needed).
//!
//! Per tick: one `NtQuerySystemInformation(SystemProcessInformation)` snapshot gives every
//! thread's scheduler state (Running/Ready/Waiting + KWAIT_REASON), context-switch counter and
//! the process page-fault counter; system-wide Ready threads measure run-queue pressure.
//! Then each target thread is suspended, its context read, unwound by our own .pdata
//! unwinder (`unwind.rs`) and — for CPython threads — its Python frames read from the
//! interpreter (`pyframes.rs`). A waiting thread whose context-switch count did not move since
//! its last walk has not run, so its previous stack is reused without suspending it.
//! Names are resolved after the run from the modules' PDBs (`pdb.rs`) or export tables.
//!
//! ETW (kernel SampledProfile/CSwitch/ReadyThread) needs an elevated token. Elevation is
//! detected and reported; v1 always uses this user-mode path.

use crate::classify::{is_interpreter_module, OsWait};
use crate::pe::{self, RuntimeFunction};
use crate::pyframes::{Mem, PyReader};
use crate::ring::{self, SampleRing};
use crate::symbols::{FrameInfo, FrameTable};
use crate::unwind::{self, Regs};
use crate::{should_stop, Backend, Cfg, Collected, CpuReport, PmuCounters, PythonInfo, Target};
use fta_prof_model as model;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::ffi::c_void;
use std::time::{Duration, Instant};
use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;

pub(crate) type Handle = *mut c_void;

#[link(name = "ntdll")]
extern "system" {
    fn NtQuerySystemInformation(class: u32, buf: *mut c_void, len: u32, ret: *mut u32) -> i32;
}
#[link(name = "kernel32")]
extern "system" {
    pub(crate) fn GetCurrentProcessId() -> u32;
    pub(crate) fn OpenProcess(access: u32, inherit: i32, pid: u32) -> Handle;
    pub(crate) fn OpenThread(access: u32, inherit: i32, tid: u32) -> Handle;
    pub(crate) fn CloseHandle(h: Handle) -> i32;
    fn ReadProcessMemory(h: Handle, addr: *const c_void, buf: *mut c_void, len: usize, read: *mut usize) -> i32;
    fn SuspendThread(h: Handle) -> u32;
    fn ResumeThread(h: Handle) -> u32;
    fn GetThreadContext(h: Handle, ctx: *mut CONTEXT) -> i32;
    pub(crate) fn WaitForSingleObject(h: Handle, ms: u32) -> u32;
    fn QueryPerformanceCounter(v: *mut i64) -> i32;
    pub(crate) fn QueryPerformanceFrequency(v: *mut i64) -> i32;
    pub(crate) fn GetCurrentProcess() -> Handle;
    fn K32EnumProcessModulesEx(h: Handle, mods: *mut Handle, cb: u32, needed: *mut u32, filter: u32) -> i32;
    fn K32GetModuleFileNameExW(h: Handle, m: Handle, name: *mut u16, size: u32) -> u32;
    fn K32GetModuleInformation(h: Handle, m: Handle, info: *mut ModInfo, cb: u32) -> i32;
    pub(crate) fn GetThreadDescription(h: Handle, desc: *mut *mut u16) -> i32;
    pub(crate) fn LocalFree(p: *mut c_void) -> *mut c_void;
    fn CreateWaitableTimerExW(attr: *const c_void, name: *const u16, flags: u32, access: u32) -> Handle;
    fn SetWaitableTimer(h: Handle, due: *const i64, period: i32, f: *const c_void, arg: *const c_void, resume: i32) -> i32;
    pub(crate) fn SetThreadPriority(h: Handle, p: i32) -> i32;
    pub(crate) fn GetCurrentThread() -> Handle;
    fn QueryThreadCycleTime(h: Handle, cyc: *mut u64) -> i32;
    fn IsWow64Process(h: Handle, wow: *mut i32) -> i32;
    fn GetProcessTimes(h: Handle, create: *mut u64, exit: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
}
#[link(name = "advapi32")]
extern "system" {
    fn OpenProcessToken(h: Handle, access: u32, tok: *mut Handle) -> i32;
    fn GetTokenInformation(tok: Handle, class: u32, info: *mut c_void, len: u32, ret: *mut u32) -> i32;
}

#[repr(C)]
struct ModInfo { base: *mut c_void, size: u32, entry: *mut c_void }

pub(crate) const PROCESS_QUERY_INFORMATION: u32 = 0x0400;
pub(crate) const PROCESS_VM_READ: u32 = 0x0010;
pub(crate) const SYNCHRONIZE: u32 = 0x0010_0000;
pub(crate) const THREAD_ACCESS: u32 = 0x0002 | 0x0008 | 0x0800; // SUSPEND_RESUME | GET_CONTEXT | QUERY_LIMITED_INFORMATION
/// Max stack walks per tick: bounds sampler cost when hundreds of threads are busy.
const WALK_BUDGET: usize = 24;
const CONTEXT_CONTROL_INTEGER: u32 = 0x0010_0003;

pub fn qpc_ns() -> u64 {
    static mut FREQ: i64 = 0;
    let mut c = 0i64;
    unsafe {
        if FREQ == 0 { QueryPerformanceFrequency(&raw mut FREQ); }
        QueryPerformanceCounter(&mut c);
        (c as i128 * 1_000_000_000 / FREQ as i128) as u64
    }
}

/// CPU time (user + kernel, ns) used so far by this (profiler) process.
pub fn self_cpu_ns() -> u64 {
    let (mut c, mut e, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) };
    (k + u) * 100
}

pub fn is_admin() -> bool {
    unsafe {
        let mut tok: Handle = std::ptr::null_mut();
        if OpenProcessToken(GetCurrentProcess(), 0x0008, &mut tok) == 0 { return false; }
        let mut elev = 0u32;
        let mut ret = 0u32;
        let ok = GetTokenInformation(tok, 20, &mut elev as *mut u32 as *mut c_void, 4, &mut ret);
        CloseHandle(tok);
        ok != 0 && elev != 0
    }
}

pub struct ProcMem(pub Handle);
unsafe impl Send for ProcMem {}
impl Mem for ProcMem {
    #[inline]
    fn read(&self, addr: u64, buf: &mut [u8]) -> bool {
        let mut n = 0usize;
        unsafe { ReadProcessMemory(self.0, addr as *const c_void, buf.as_mut_ptr() as *mut c_void, buf.len(), &mut n) != 0 && n == buf.len() }
    }
}

pub(crate) struct Module {
    pub(crate) base: u64,
    end: u64,
    pub(crate) name: String,
    path: String,
    pub(crate) is_interp: bool,
    pdata: Option<Vec<RuntimeFunction>>,
    ui: unwind::UiCache,
    syms: Option<Vec<crate::pdb::FuncSym>>,
}

pub(crate) struct Modules { pub(crate) list: Vec<Module>, pub(crate) last_refresh: Option<Instant> }

impl Modules {
    pub(crate) fn refresh(&mut self, h: Handle) {
        self.last_refresh = Some(Instant::now());
        let mut mods: Vec<Handle> = vec![std::ptr::null_mut(); 2048];
        let mut needed = 0u32;
        unsafe {
            if K32EnumProcessModulesEx(h, mods.as_mut_ptr(), (mods.len() * 8) as u32, &mut needed, 3) == 0 { return; }
        }
        let n = (needed as usize / 8).min(mods.len());
        let mut name = [0u16; 1024];
        for &m in &mods[..n] {
            let mut mi = ModInfo { base: std::ptr::null_mut(), size: 0, entry: std::ptr::null_mut() };
            unsafe { if K32GetModuleInformation(h, m, &mut mi, std::mem::size_of::<ModInfo>() as u32) == 0 { continue; } }
            let base = mi.base as u64;
            if self.list.iter().any(|x| x.base == base) { continue; }
            let len = unsafe { K32GetModuleFileNameExW(h, m, name.as_mut_ptr(), name.len() as u32) } as usize;
            let path = String::from_utf16_lossy(&name[..len]);
            let short = path.rsplit('\\').next().unwrap_or(&path).to_string();
            self.list.push(Module { base, end: base + mi.size as u64, is_interp: is_interpreter_module(&short), name: short, path, pdata: None, ui: HashMap::new(), syms: None });
        }
        self.list.sort_by_key(|m| m.base);
    }
    #[inline]
    pub(crate) fn find(&self, addr: u64) -> Option<usize> {
        let i = self.list.partition_point(|m| m.base <= addr);
        if i == 0 { return None; }
        if addr < self.list[i - 1].end { Some(i - 1) } else { None }
    }
}

struct Thr {
    h: Handle,
    last_cyc: u64,
    last_in_syscall: bool,
    first_cs: u32,
    last_cs: u32,
    has_stack: bool,
    frames: Vec<u32>,
}

/// Parsed per-thread row of one snapshot.
#[derive(Clone, Copy)]
pub(crate) struct Row { pub(crate) tid: u32, pub(crate) state: u32, pub(crate) wait: u32, pub(crate) cs: u32 }

pub(crate) fn os_wait(kwait: u32) -> OsWait {
    match kwait {
        4 | 11 => OsWait::Sleep,             // DelayExecution / WrDelayExecution
        1 | 2 | 8 | 9 => OsWait::PageIn,     // FreePage / PageIn / WrFreePage / WrPageIn
        5 | 12 => OsWait::Unknown,          // Suspended: almost always our own SuspendThread
        15 => OsWait::Queue,                 // WrQueue (thread-pool / IOCP idle)
        0 | 6 | 7 | 13 | 37 => OsWait::Object, // Executive / UserRequest / WrExecutive / WrUserRequest / WrAlertByThreadId
        _ => OsWait::Unknown,
    }
}

pub fn collect(cfg: &Cfg) -> Result<Collected, String> {
    let admin = is_admin();
    let mut child = None;
    let pid = match &cfg.target {
        Target::Attach(p) => *p,
        Target::Spawn(cmd) => {
            if cmd.is_empty() { return Err("empty command".into()); }
            let mut c = std::process::Command::new(&cmd[0]);
            c.args(&cmd[1..]);
            for (k, v) in &cfg.env { c.env(k, v); }
            let ch = c.spawn().map_err(|e| format!("spawn {:?}: {e}", cmd[0]))?;
            let p = ch.id();
            child = Some(ch);
            p
        }
    };
    let hproc = unsafe { OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ | SYNCHRONIZE, 0, pid) };
    if hproc.is_null() { return Err(format!("OpenProcess({pid}) failed — need same user or admin")); }
    let mut wow = 0i32;
    unsafe { IsWow64Process(hproc, &mut wow) };
    if wow != 0 { return Err("32-bit (WOW64) targets are not supported".into()); }
    let mem = ProcMem(hproc);

    let hz = cfg.hz.clamp(10, 4000);
    let period_ns = 1_000_000_000u64 / hz as u64;
    let cores = std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(1);
    let timer = unsafe { CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), 0x2, 0x1F0003) };

    let mut ring = SampleRing::new(cfg.max_samples, cfg.max_frames);
    let mut frames = FrameTable::new();
    let mut mods = Modules { list: vec![], last_refresh: None };
    mods.refresh(hproc);
    let mut threads: HashMap<u32, Thr> = HashMap::new();
    let mut thread_names: HashMap<u32, String> = HashMap::new();
    let mut rows: Vec<Row> = Vec::with_capacity(1024);
    let mut native: Vec<u64> = Vec::with_capacity(cfg.max_frames);
    let mut native_interp: Vec<bool> = Vec::with_capacity(cfg.max_frames);
    let mut pyst: Vec<(u64, u32)> = Vec::with_capacity(cfg.max_frames);
    let mut ids: Vec<u32> = Vec::with_capacity(cfg.max_frames);
    let mut stackbuf = vec![0u8; 64 * 1024];
    let mut py: Option<PyReader> = None;
    let mut pyinfo = PythonInfo { reason: "no CPython interpreter module seen".into(), ..Default::default() };
    let mut py_tried_at: Option<Instant> = None;

    let mut rep = CpuReport { pid, cores, hz_requested: hz, ..Default::default() };
    rep.backend = Backend {
        name: "windows-usermode".into(),
        admin,
        reason: if admin { "elevated: ETW kernel sampling available, but v1 uses the user-mode sampler (SuspendThread+GetThreadContext+own .pdata unwinder, NtQuerySystemInformation states)".into() }
                else { "not elevated: ETW kernel SampledProfile/CSwitch need admin → user-mode sampler (SuspendThread+GetThreadContext+own .pdata unwinder, NtQuerySystemInformation states)".into() },
    };
    rep.pmu = PmuCounters { available: false, reason: "Windows PMU counters need an elevated ETW kernel session with PMC sources; not collected by the user-mode backend".into(), ..Default::default() };

    // the sampler must not be starved by an oversubscribed target (it sleeps most of each period)
    unsafe { SetThreadPriority(GetCurrentThread(), 15) };
    let t_start = Instant::now();
    let t0_ns = qpc_ns();
    let cpu0 = self_cpu_ns();
    let mut first_pf: Option<u32> = None;
    let mut last_pf = 0u32;
    let mut runnable_sum = 0u64;
    let mut sys_ready_sum = 0u64;
    let mut sampler_ns = 0u64;
    let mut next = qpc_ns();
    let mut tick: u64 = 0;
    let mut exited = false;
    let mut seen_seq = 0u64;
    let mut snaps = 0u64;
    let snap_stop = Arc::new(AtomicBool::new(false));
    let shared = Arc::new(Mutex::new(SnapShared::default()));
    let snap_thread = {
        let (sh, st) = (shared.clone(), snap_stop.clone());
        let every = Duration::from_millis(50);
        std::thread::Builder::new().name("fta-cpu-snapshot".into()).spawn(move || snapshot_loop(pid, sh, st, every)).map_err(|e| e.to_string())?
    };
    // wait for the first snapshot
    while shared.lock().unwrap().seq == 0 && !snap_thread.is_finished() { std::thread::sleep(Duration::from_millis(1)); }

    while !exited {
        if should_stop(cfg) { break; }
        if let Some(d) = cfg.duration { if t_start.elapsed() >= d { break; } }
        if unsafe { WaitForSingleObject(hproc, 0) } == 0 { exited = true; }
        // pace
        next += period_ns;
        let now = qpc_ns();
        if next > now {
            let due: i64 = -(((next - now) / 100) as i64).max(1);
            unsafe {
                if !timer.is_null() && SetWaitableTimer(timer, &due, 0, std::ptr::null(), std::ptr::null(), 0) != 0 {
                    WaitForSingleObject(timer, 1000);
                } else {
                    std::thread::sleep(Duration::from_nanos(next - now));
                }
            }
        } else if now - next > 50 * period_ns {
            next = now; // fell far behind: don't burst
        }
        let tick_start = qpc_ns();

        // ---- latest scheduler snapshot (background thread, ~20 Hz: a full system snapshot is ms-scale)
        {
            let g = shared.lock().unwrap();
            if let Some(e) = &g.err { return Err(e.clone()); }
            if g.seq != seen_seq {
                seen_seq = g.seq;
                if !g.found { break; }
                rows.clear();
                rows.extend_from_slice(&g.rows);
                if first_pf.is_none() { first_pf = Some(g.pf); }
                last_pf = g.pf;
                sys_ready_sum += g.sys_ready as u64;
                snaps += 1;
                // run-queue view of the scheduler itself: Running + Ready target threads
                let rn = target_runnable(&rows);
                if rn > cores { rep.oversubscribed_ticks += 1; }
                rep.max_runnable = rep.max_runnable.max(rn);
                runnable_sum += rn as u64;
            }
        }
        // ---- modules / python discovery
        let need_mods = mods.last_refresh.map(|t| t.elapsed() > Duration::from_millis(if py.is_none() { 100 } else { 1000 })).unwrap_or(true);
        if need_mods { mods.refresh(hproc); }
        if cfg.python && py.is_none() && py_tried_at.map(|t| t.elapsed() > Duration::from_millis(100)).unwrap_or(true) {
            py_tried_at = Some(Instant::now());
            let (r, info) = find_python(&mem, &mods);
            pyinfo = info;
            py = r;
        }
        if let Some(r) = py.as_mut() {
            if tick % 50 == 0 || rows.iter().any(|row| !threads.contains_key(&row.tid)) { r.refresh_threads(&mem); }
        }

        // ---- per thread: instantaneous state = (cycles consumed since last tick?) + (PC at a syscall?)
        let ts = qpc_ns();
        // one GIL read per tick: who holds it right now
        let gil_now = py.as_ref().and_then(|r| r.gil_holder(&mem));
        let mut runnable = 0u32;
        let mut walks = 0usize;
        let nrows = rows.len();
        for k in 0..nrows {
            // rotate the start so a capped walk budget is shared fairly between threads
            let row = rows[(k + tick as usize) % nrows];
            if matches!(row.state, 4 | 0) { continue; } // terminated / initialized
            let thr = threads.entry(row.tid).or_insert_with(|| {
                let h = unsafe { OpenThread(THREAD_ACCESS, 0, row.tid) };
                if !h.is_null() {
                    let mut d: *mut u16 = std::ptr::null_mut();
                    unsafe {
                        if GetThreadDescription(h, &mut d) >= 0 && !d.is_null() {
                            let mut n = 0;
                            while *d.add(n) != 0 && n < 256 { n += 1; }
                            let s = String::from_utf16_lossy(std::slice::from_raw_parts(d, n));
                            if !s.is_empty() { thread_names.insert(row.tid, s); }
                            LocalFree(d as *mut c_void);
                        }
                    }
                }
                Thr { h, last_cyc: 0, first_cs: row.cs, last_cs: row.cs, has_stack: false, last_in_syscall: false, frames: Vec::with_capacity(cfg.max_frames) }
            });
            if thr.h.is_null() { continue; }
            thr.last_cs = row.cs;
            let mut cyc = 0u64;
            unsafe { QueryThreadCycleTime(thr.h, &mut cyc) };
            let ran = cyc != thr.last_cyc;
            thr.last_cyc = cyc;
            let snap_ready = matches!(row.state, 1 | 3 | 7);
            let snap_hint = if row.state == 5 { os_wait(row.wait) } else { OsWait::Object };
            let (state, hint);
            if !ran && thr.has_stack {
                // did not run since the last tick: same stack, still blocked (or queued)
                if snap_ready && !thr.last_in_syscall { state = ring::ST_READY; hint = 0; } else { state = ring::ST_WAITING; hint = snap_hint.to_u8(); }
            } else if (walks >= WALK_BUDGET || qpc_ns() - tick_start > 2 * period_ns) && thr.has_stack {
                // over this tick's walk budget (many busy threads): keep the last stack, state from cycles/snapshot
                if snap_ready { state = ring::ST_READY; hint = 0; } else if thr.last_in_syscall { state = ring::ST_WAITING; hint = snap_hint.to_u8(); } else { state = ring::ST_RUNNING; hint = 0; }
            } else {
                walks += 1;
                let Some(in_sys) = walk_thread(thr.h, &mem, &mut mods, &mut stackbuf, &mut native, &mut native_interp, cfg.max_frames) else { continue };
                thr.last_in_syscall = in_sys;
                if in_sys { state = ring::ST_WAITING; hint = snap_hint.to_u8(); } else { state = ring::ST_RUNNING; hint = 0; }
                if let Some(r) = py.as_mut() { r.stack(&mem, row.tid, &mut pyst); } else { pyst.clear(); }
                // splice: native leaf frames up to the first interpreter frame, then Python frames
                ids.clear();
                for (i, &a) in native.iter().enumerate() {
                    ids.push(frames.native_id_deferred(a));
                    if !pyst.is_empty() && native_interp[i] { break; }
                }
                for &(code, line) in pyst.iter() {
                    if ids.len() >= cfg.max_frames { break; }
                    let r = py.as_mut().unwrap();
                    let id = frames.py_id(code, line, || match r.code_info(&mem, code) {
                        Some(ci) => FrameInfo::new("python".into(), ci.qualname.clone(), Some(ci.filename.clone()), Some(line), model::Lang::Python),
                        None => FrameInfo::new("python".into(), "<unknown>".into(), None, Some(line), model::Lang::Python),
                    });
                    ids.push(id);
                }
                thr.frames.clear();
                thr.frames.extend_from_slice(&ids);
                thr.has_stack = true;
            }
            if state != ring::ST_WAITING { runnable += 1; }
            ring.push(ts, row.tid, state, hint, &thr.frames);
            if let (Some(h), Some(r)) = (gil_now, py.as_ref()) {
                if r.has_thread(row.tid) { ring.annotate_last(if h == row.tid { ring::GIL_HELD } else { ring::GIL_NOT_HELD }, ring::NO_WAKER); }
            }
        }
        let _ = runnable;
        tick += 1;
        sampler_ns += qpc_ns() - tick_start;
    }

    snap_stop.store(true, Ordering::Relaxed);
    let _ = snap_thread.join();
    let wall_ns = qpc_ns() - t0_ns;
    // resolve names now that the run is over (module list snapshot + PDBs on disk)
    mods.refresh(hproc);
    frames.resolve_pending(|addr| symbolize(&mem, &mut mods, addr));
    let mut thread_cswitch = HashMap::new();
    for (tid, t) in &threads {
        rep.context_switches += t.last_cs.wrapping_sub(t.first_cs) as u64;
        thread_cswitch.insert(*tid, t.last_cs.wrapping_sub(t.first_cs) as u64);
        if !t.h.is_null() {
            // names set after the thread was first seen (e.g. by the thread itself) count too
            if !thread_names.contains_key(tid) {
                let mut d: *mut u16 = std::ptr::null_mut();
                unsafe {
                    if GetThreadDescription(t.h, &mut d) >= 0 && !d.is_null() {
                        let mut n = 0;
                        while *d.add(n) != 0 && n < 256 { n += 1; }
                        let s = String::from_utf16_lossy(std::slice::from_raw_parts(d, n));
                        if !s.is_empty() { thread_names.insert(*tid, s); }
                        LocalFree(d as *mut c_void);
                    }
                }
            }
            unsafe { CloseHandle(t.h) };
        }
    }
    let secs = wall_ns as f64 / 1e9;
    rep.wall_ns = wall_ns;
    rep.ticks = tick;
    rep.hz_achieved = tick as f64 / secs.max(1e-9);
    rep.sampler_ns_per_tick = sampler_ns as f64 / tick.max(1) as f64;
    rep.mean_runnable = runnable_sum as f64 / snaps.max(1) as f64;
    rep.runnable_observations = snaps;
    rep.notes.push(format!("runnable/oversubscription measured over {snaps} scheduler snapshots (~20 Hz); oversubscribed_ticks counts snapshots"));
    let cpu = self_cpu_ns().saturating_sub(cpu0);
    rep.notes.push(format!("profiler process CPU {:.0} ms over {:.2} s ({:.1}% of one core)", cpu as f64 / 1e6, secs, cpu as f64 / wall_ns.max(1) as f64 * 100.0));
    rep.system_ready_mean = sys_ready_sum as f64 / snaps.max(1) as f64;
    rep.context_switch_rate_hz = rep.context_switches as f64 / secs.max(1e-9);
    rep.page_faults = last_pf.wrapping_sub(first_pf.unwrap_or(last_pf)) as u64;
    rep.page_fault_rate_hz = rep.page_faults as f64 / secs.max(1e-9);
    rep.python = pyinfo;
    rep.gil.reason = if py.as_ref().map(|r| r.gil_supported()).unwrap_or(false) { "GIL lock word + last_holder read once per tick".into() } else { "no readable CPython GIL state (no Python, or unsupported build)".into() };
    rep.offcpu.reason = "waker stacks and run-queue latency need the ETW backend (elevated)".into();
    rep.alloc.reason = "allocation sampling needs the ETW backend (elevated)".into();
    rep.pmu.intel_pt = crate::hw::intel_pt_status();
    rep.pmu.topdown_reason = "PMU counters need the ETW backend (elevated)".into();
    if !timer.is_null() { unsafe { CloseHandle(timer) }; }
    unsafe { CloseHandle(hproc) };
    if let Some(mut ch) = child {
        if !exited && (should_stop(cfg) || cfg.duration.is_some()) { let _ = ch.kill(); }
        let _ = ch.wait();
    }
    Ok(Collected { ring, frames, thread_names, thread_cswitch, report: rep, t0_ns, wakers: vec![] })
}

/// Locate the CPython runtime in the target: 3.13+ via the `PyRuntime` section (`_Py_DebugOffsets`),
/// 3.10–3.12 via the exported `_PyRuntime` + per-version offset table.
pub(crate) fn find_python(mem: &ProcMem, mods: &Modules) -> (Option<PyReader>, PythonInfo) {
    let mut info = PythonInfo { reason: "no CPython interpreter module seen".into(), ..Default::default() };
    for m in mods.list.iter().filter(|m| m.is_interp) {
        info.detected = true;
        let Some(pe) = pe::read_pe(mem, m.base) else { continue };
        if let Some(s) = pe.sections.iter().find(|s| s.name.starts_with(b"PyRuntim")) {
            match PyReader::new(mem, m.base + s.va as u64) {
                Ok(r) => { info.version = r.version(); info.frames_recovered = true; info.reason = format!("_Py_DebugOffsets found in {}", m.name); return (Some(r), info); }
                Err(e) => info.reason = format!("{}: {e}", m.name), // < 3.13: fall through to the offset table
            }
        }
        let lname = m.name.to_ascii_lowercase();
        let minor = lname.strip_prefix("python3").and_then(|r| r.strip_suffix(".dll")).and_then(|d| d.parse::<u64>().ok());
        let exports = pe::read_exports(mem, m.base, &pe);
        let Some(rt) = exports.iter().find(|e| e.1 == "_PyRuntime").map(|e| m.base + e.0 as u64) else {
            info.reason = format!("{}: no PyRuntime section and no _PyRuntime export: interpreter/native/CUDA split only", m.name);
            continue;
        };
        // exact PY_VERSION_HEX when exported (3.11+), else the minor from the DLL name
        let vhex = exports.iter().find(|e| e.1 == "Py_Version").and_then(|e| mem.u32(m.base + e.0 as u64)).map(|v| v as u64)
            .or(minor.map(|mi| 0x0300_0000 | (mi << 16)));
        let Some(vhex) = vhex else { info.reason = format!("{}: CPython version unknown", m.name); continue };
        match PyReader::from_table(mem, rt, vhex) {
            Ok(r) => { info.version = r.version(); info.frames_recovered = true; info.reason = format!("_PyRuntime export + CPython {} offset table in {}", r.version(), m.name); return (Some(r), info); }
            Err(e) => info.reason = format!("{}: {e}", m.name),
        }
    }
    (None, info)
}

#[derive(Default)]
struct SnapShared { rows: Vec<Row>, sys_ready: u32, pf: u32, found: bool, seq: u64, err: Option<String> }

fn target_runnable(rows: &[Row]) -> u32 { rows.iter().filter(|r| matches!(r.state, 1 | 2 | 3 | 7)).count() as u32 }

/// One `NtQuerySystemInformation(SystemProcessInformation)` into `snap` (grown as needed).
pub(crate) fn query_snapshot(snap: &mut Vec<u8>) -> Result<(), String> {
    let mut ret = 0u32;
    loop {
        let st = unsafe { NtQuerySystemInformation(5, snap.as_mut_ptr() as *mut c_void, snap.len() as u32, &mut ret) };
        if st == 0xC0000004u32 as i32 { let n = (ret as usize).max(snap.len()) * 2; snap.resize(n, 0); continue; }
        return if st == 0 { Ok(()) } else { Err(format!("NtQuerySystemInformation: {st:#x}")) };
    }
}

/// Parse a snapshot: target threads into `rows`; returns (system-wide Ready threads, target page faults, target found).
pub(crate) fn parse_snapshot(snap: &[u8], pid: u32, rows: &mut Vec<Row>) -> (u32, u32, bool) {
    rows.clear();
    let (mut sys_ready, mut pf, mut found) = (0u32, 0u32, false);
    let mut off = 0usize;
    loop {
        let p = &snap[off..];
        let next_off = u32::from_le_bytes(p[0..4].try_into().unwrap()) as usize;
        let nthreads = u32::from_le_bytes(p[4..8].try_into().unwrap()) as usize;
        let ppid = u64::from_le_bytes(p[80..88].try_into().unwrap()) as u32;
        for t in 0..nthreads {
            let r = &p[256 + t * 80..256 + (t + 1) * 80];
            let state = u32::from_le_bytes(r[68..72].try_into().unwrap());
            if matches!(state, 1 | 3 | 7) { sys_ready += 1; }
            if ppid == pid {
                rows.push(Row {
                    tid: u64::from_le_bytes(r[48..56].try_into().unwrap()) as u32,
                    cs: u32::from_le_bytes(r[64..68].try_into().unwrap()),
                    state,
                    wait: u32::from_le_bytes(r[72..76].try_into().unwrap()),
                });
            }
        }
        if ppid == pid { found = true; pf = u32::from_le_bytes(p[128..132].try_into().unwrap()); }
        if next_off == 0 { break; }
        off += next_off;
    }
    (sys_ready, pf, found)
}

/// Background scheduler snapshots: thread states/wait reasons/context switches of the target,
/// system-wide Ready count, process page faults. Buffers are swapped, not reallocated.
fn snapshot_loop(pid: u32, shared: Arc<Mutex<SnapShared>>, stop: Arc<AtomicBool>, every: Duration) {
    let mut snap: Vec<u8> = vec![0u8; 4 << 20];
    let mut rows: Vec<Row> = Vec::with_capacity(1024);
    unsafe { SetThreadPriority(GetCurrentThread(), 2) };
    while !stop.load(Ordering::Relaxed) {
        let t = Instant::now();
        if let Err(e) = query_snapshot(&mut snap) { shared.lock().unwrap().err = Some(e); return; }
        let (sys_ready, pf, found) = parse_snapshot(&snap, pid, &mut rows);
        {
            let mut g = shared.lock().unwrap();
            std::mem::swap(&mut g.rows, &mut rows);
            g.sys_ready = sys_ready;
            g.pf = pf;
            g.found = found;
            g.seq += 1;
        }
        if !found { return; }
        let el = t.elapsed();
        if el < every { std::thread::sleep(every - el); }
    }
}

/// Suspend → context → unwind → resume. Fills leaf-first addresses (return addresses − 1).
/// Returns whether the thread is parked at a `syscall` instruction (blocked in the kernel), or None.
pub(crate) fn walk_thread(h: Handle, mem: &ProcMem, mods: &mut Modules, stack: &mut [u8], out: &mut Vec<u64>, interp: &mut Vec<bool>, max: usize) -> Option<bool> {
    out.clear();
    interp.clear();
    let mut in_sys = false;
    unsafe {
        if SuspendThread(h) == u32::MAX { return None; }
        let mut ctx: CONTEXT = std::mem::zeroed();
        ctx.ContextFlags = CONTEXT_CONTROL_INTEGER;
        if GetThreadContext(h, &mut ctx) != 0 {
            // one read of the top of the stack while suspended; the unwinder reads from this copy
            let mut got = stack.len();
            while got >= 4096 && !mem.read(ctx.Rsp, &mut stack[..got]) { got /= 2; }
            if got < 4096 { got = 0; }
            let snap = unwind::StackSnap { lo: ctx.Rsp, buf: &stack[..got], proc: mem };
            let mut regs = Regs { rip: ctx.Rip, r: [ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx, ctx.Rsp, ctx.Rbp, ctx.Rsi, ctx.Rdi, ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15] };
            let mut b2 = [0u8; 2];
            in_sys = mem.read(ctx.Rip - 2, &mut b2) && b2 == [0x0f, 0x05];
            let mut refreshed = false;
            while out.len() < max && regs.rip > 0x10000 {
                let mi = match mods.find(regs.rip) {
                    Some(i) => i,
                    None if !refreshed && mods.last_refresh.map(|t| t.elapsed() > Duration::from_millis(20)).unwrap_or(true) => {
                        refreshed = true;
                        mods.refresh(mem.0);
                        match mods.find(regs.rip) { Some(i) => i, None => { out.push(regs.rip); interp.push(false); break; } }
                    }
                    None => { out.push(regs.rip); interp.push(false); break; }
                };
                out.push(if out.is_empty() { regs.rip } else { regs.rip - 1 });
                let m = &mut mods.list[mi];
                interp.push(m.is_interp);
                if m.pdata.is_none() {
                    m.pdata = Some(pe::read_pe(mem, m.base).map(|p| pe::read_pdata(mem, m.base, &p)).unwrap_or_default());
                }
                let sp = regs.r[unwind::RSP];
                if !unwind::step(&snap, mem, m.base, m.pdata.as_ref().unwrap(), &mut m.ui, &mut regs) { break; }
                if regs.r[unwind::RSP] <= sp { break; }
            }
        }
        ResumeThread(h);
    }
    Some(in_sys)
}

pub(crate) fn symbolize(live: &ProcMem, mods: &mut Modules, addr: u64) -> FrameInfo {
    let Some(i) = mods.find(addr) else { return FrameInfo::new("?".into(), format!("{addr:#x}"), None, None, model::Lang::Native) };
    let m = &mut mods.list[i];
    if m.syms.is_none() {
        let mut syms = vec![];
        // prefer the image file on disk (works after the target exited), else live memory
        let file = pe::FileImage::open(&m.path, m.base);
        let mem: &dyn Mem = match &file { Some(f) => f, None => live };
        if let Some(pe) = pe::read_pe(mem, m.base) {
            let secs: Vec<u32> = pe.sections.iter().map(|s| s.va).collect();
            let mut cands = vec![];
            if let Some(p) = pe::read_pdb_path(mem, m.base, &pe) {
                cands.push(p.clone());
                if let Some(f) = p.rsplit(['\\', '/']).next() {
                    if let Some(dir) = m.path.rsplit_once('\\').map(|x| x.0) { cands.push(format!("{dir}\\{f}")); }
                }
            }
            if let Some(stem) = m.path.rsplit_once('.').map(|x| x.0) { cands.push(format!("{stem}.pdb")); }
            for c in cands {
                if let Ok(data) = std::fs::read(&c) {
                    if let Some(s) = crate::pdb::load_functions(&data, &secs) { if !s.is_empty() { syms = s; break; } }
                }
            }
            if syms.is_empty() {
                syms = pe::read_exports(mem, m.base, &pe).into_iter().map(|(rva, name)| crate::pdb::FuncSym { rva, size: 0, name }).collect();
            }
        }
        m.syms = Some(syms);
    }
    let rva = (addr - m.base) as u32;
    let func = crate::pdb::lookup(m.syms.as_ref().unwrap(), rva).map(|f| f.name.clone()).unwrap_or_else(|| format!("+{rva:#x}"));
    let lang = if func.contains("::") && !m.is_interp { model::Lang::Rust } else { model::Lang::Native };
    FrameInfo::new(m.name.clone(), func, None, None, lang).with_image(m.path.clone(), rva as u64)
}
