//! Live CUPTI collector (Activity API). Used both in-process ([`InProcess`]) and from the
//! injection library (`InitializeInjection`, loaded by CUDA via `CUDA_INJECTION64_PATH`).
//!
//! Low-overhead design:
//! - Activity API only on the hot path (CUPTI writes records into our buffers on the GPU/driver
//!   side; application threads never call into our code per API call).
//! - Large reusable buffers from a pool (no allocation per buffer after warm-up).
//! - Records are converted into fixed 88-byte [`RawRec`]s in a reused Vec and written as one
//!   binary frame per CUPTI buffer; strings are interned by pointer once.
//! - Dormant mode: no activity kinds enabled (only one-shot DEVICE/CONTEXT) → ~zero overhead
//!   until switched on via the control file for N seconds.
use crate::format::{self, kind, RawRec, Stats, StateChange};
use crate::Cfg;
use cupti_sys::*;
use std::result::Result;
use std::collections::HashMap;
use std::io::Write;
use std::os::raw::c_char;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Interns CUPTI-owned C strings (by pointer) and API callback names (by domain/cbid).
pub struct Interner {
    by_ptr: HashMap<usize, u32>,
    by_key: HashMap<u64, u32>,
    next: u32,
    /// Pending STR payload (written before the records that reference it).
    pub pending: Vec<u8>,
    cupti: Option<Cupti>,
}

impl Interner {
    pub fn new(cupti: Option<Cupti>) -> Self { Interner { by_ptr: HashMap::new(), by_key: HashMap::new(), next: 1, pending: Vec::new(), cupti } }
    fn add(&mut self, bytes: &[u8]) -> u32 { let id = self.next; self.next += 1; format::push_str(&mut self.pending, id, bytes); id }
    /// # Safety: `p` must be null or a valid NUL-terminated string.
    pub unsafe fn cstr(&mut self, p: *const c_char) -> u32 {
        if p.is_null() { return 0; }
        if let Some(&id) = self.by_ptr.get(&(p as usize)) { return id; }
        let id = self.add(std::ffi::CStr::from_ptr(p).to_bytes());
        self.by_ptr.insert(p as usize, id);
        id
    }
    pub fn api(&mut self, domain: u32, cbid: u32) -> u32 {
        let key = (domain as u64) << 32 | cbid as u64;
        if let Some(&id) = self.by_key.get(&key) { return id; }
        let mut p: *const c_char = std::ptr::null();
        let name = match &self.cupti {
            Some(c) if unsafe { c.cuptiGetCallbackName(domain as CUpti_CallbackDomain, cbid, &mut p) } == CUPTI_SUCCESS && !p.is_null() =>
                unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy().into_owned(),
            _ => format!("{}:{cbid}", if domain == CUPTI_CB_DOMAIN_RUNTIME_API as u32 { "runtime" } else { "driver" }),
        };
        let id = self.add(name.as_bytes());
        self.by_key.insert(key, id);
        id
    }
    pub fn label(&mut self, key: u64, s: &str) -> u32 {
        let key = key | 1 << 63;
        if let Some(&id) = self.by_key.get(&key) { return id; }
        let id = self.add(s.as_bytes());
        self.by_key.insert(key, id);
        id
    }
}

pub fn overhead_name(k: u32) -> &'static str {
    match k as i64 {
        x if x == CUPTI_ACTIVITY_OVERHEAD_DRIVER_COMPILER as i64 => "driver_compiler",
        x if x == CUPTI_ACTIVITY_OVERHEAD_CUPTI_BUFFER_FLUSH as i64 => "cupti_buffer_flush",
        x if x == CUPTI_ACTIVITY_OVERHEAD_CUPTI_INSTRUMENTATION as i64 => "cupti_instrumentation",
        x if x == CUPTI_ACTIVITY_OVERHEAD_CUPTI_RESOURCE as i64 => "cupti_resource",
        x if x == CUPTI_ACTIVITY_OVERHEAD_LAZY_FUNCTION_LOADING as i64 => "lazy_function_loading",
        x if x == CUPTI_ACTIVITY_OVERHEAD_COMMAND_BUFFER_FULL as i64 => "command_buffer_full",
        x if x == CUPTI_ACTIVITY_OVERHEAD_ACTIVITY_BUFFER_REQUEST as i64 => "activity_buffer_request",
        x if x == CUPTI_ACTIVITY_OVERHEAD_UVM_ACTIVITY_INIT as i64 => "uvm_activity_init",
        _ => "unknown",
    }
}

/// Convert one CUPTI activity record (current CUDA 13.x struct versions) to a RawRec.
/// # Safety
/// `rec` must point to a valid CUPTI activity record of the kind in its header.
pub unsafe fn encode(rec: *const CUpti_Activity, it: &mut Interner) -> Option<RawRec> {
    let k = (*rec).kind;
    let mut r = RawRec::default();
    match k {
        CUPTI_ACTIVITY_KIND_KERNEL | CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL => {
            let a = &*(rec as *const CUpti_ActivityKernel13);
            r.kind = kind::KERNEL;
            r.device = a.deviceId; r.ctx = a.contextId; r.stream = a.streamId; r.corr = a.correlationId;
            r.name = it.cstr(a.name);
            r.start = a.start; r.end = a.end;
            r.x = a.graphNodeId; r.y = a.graphId as u64;
            r.grid = [a.gridX as u32, a.gridY as u32, a.gridZ as u32];
            r.block = [a.blockX as u32, a.blockY as u32, a.blockZ as u32];
            r.smem_dyn = a.dynamicSharedMemory as u32;
            r.regs = a.registersPerThread as u32;
        }
        CUPTI_ACTIVITY_KIND_MEMCPY => {
            let a = &*(rec as *const CUpti_ActivityMemcpy7);
            r.kind = kind::MEMCPY; r.sub = a.copyKind; r.src = a.srcKind; r.dst = a.dstKind;
            r.device = a.deviceId; r.ctx = a.contextId; r.stream = a.streamId; r.corr = a.correlationId;
            r.start = a.start; r.end = a.end; r.x = a.bytes; r.y = a.graphNodeId;
        }
        CUPTI_ACTIVITY_KIND_MEMCPY2 => {
            let a = &*(rec as *const CUpti_ActivityMemcpyPtoP4);
            r.kind = kind::MEMCPY; r.sub = 10; r.src = a.srcKind; r.dst = a.dstKind;
            r.device = a.deviceId; r.ctx = a.contextId; r.stream = a.streamId; r.corr = a.correlationId;
            r.start = a.start; r.end = a.end; r.x = a.bytes;
        }
        CUPTI_ACTIVITY_KIND_MEMSET => {
            let a = &*(rec as *const CUpti_ActivityMemset5);
            r.kind = kind::MEMSET; r.src = a.memoryKind as u8;
            r.device = a.deviceId; r.ctx = a.contextId; r.stream = a.streamId; r.corr = a.correlationId;
            r.start = a.start; r.end = a.end; r.x = a.bytes;
        }
        CUPTI_ACTIVITY_KIND_SYNCHRONIZATION => {
            let a = &*(rec as *const CUpti_ActivitySynchronization2);
            r.kind = kind::SYNC; r.sub = a.type_ as u8;
            r.ctx = a.contextId; r.stream = a.streamId; r.corr = a.correlationId;
            r.start = a.start; r.end = a.end;
        }
        CUPTI_ACTIVITY_KIND_RUNTIME | CUPTI_ACTIVITY_KIND_DRIVER | CUPTI_ACTIVITY_KIND_INTERNAL_LAUNCH_API => {
            let a = &*(rec as *const CUpti_ActivityAPI);
            let rt = k == CUPTI_ACTIVITY_KIND_RUNTIME;
            r.kind = if rt { kind::RUNTIME } else { kind::DRIVER };
            r.name = it.api(if rt { CUPTI_CB_DOMAIN_RUNTIME_API as u32 } else { CUPTI_CB_DOMAIN_DRIVER_API as u32 }, a.cbid as u32);
            r.corr = a.correlationId; r.start = a.start; r.end = a.end; r.y = a.threadId as u64; r.x = a.returnValue as u64;
        }
        CUPTI_ACTIVITY_KIND_MARKER => {
            let a = &*(rec as *const CUpti_ActivityMarker2);
            r.kind = kind::MARKER; r.sub = a.flags as u8;
            r.name = it.cstr(a.name);
            r.start = a.timestamp; r.end = a.timestamp; r.x = a.id as u64;
            r.y = a.objectId.pt.threadId as u64;
        }
        CUPTI_ACTIVITY_KIND_OVERHEAD => {
            let a = &*(rec as *const CUpti_ActivityOverhead3);
            r.kind = kind::OVERHEAD; r.sub = 0;
            r.name = it.label(a.overheadKind as u64, overhead_name(a.overheadKind as u32));
            r.start = a.start; r.end = a.end; r.corr = a.correlationId;
            if a.objectKind == CUPTI_ACTIVITY_OBJECT_THREAD || a.objectKind == CUPTI_ACTIVITY_OBJECT_PROCESS { r.y = a.objectId.pt.threadId as u64; }
        }
        CUPTI_ACTIVITY_KIND_DEVICE => {
            let a = &*(rec as *const CUpti_ActivityDevice5);
            r.kind = kind::DEVICE; r.device = a.id; r.name = it.cstr(a.name); r.x = a.globalMemorySize;
            r.grid = [a.computeCapabilityMajor, a.computeCapabilityMinor, a.numMultiprocessors];
        }
        CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION => {
            let a = &*(rec as *const CUpti_ActivityExternalCorrelation);
            r.kind = kind::EXTCORR; r.x = a.externalId; r.corr = a.correlationId;
        }
        CUPTI_ACTIVITY_KIND_CONTEXT => {
            let a = &*(rec as *const CUpti_ActivityContext3);
            r.kind = kind::CONTEXT; r.ctx = a.contextId; r.device = a.deviceId;
        }
        _ => return None,
    }
    Some(r)
}

pub(crate) enum Out { File(std::io::BufWriter<std::fs::File>), Mem(Vec<u8>) }
impl Out {
    fn write(&mut self, b: &[u8]) { match self { Out::File(f) => { let _ = f.write_all(b); } Out::Mem(v) => v.extend_from_slice(b) } }
    fn flush(&mut self) { if let Out::File(f) = self { let _ = f.flush(); } }
}

struct Writer { out: Out, it: Interner, recs: Vec<RawRec>, frame: Vec<u8> }

pub(crate) struct Engine {
    pub cupti: Cupti,
    w: Mutex<Writer>,
    pool: Mutex<Vec<usize>>,
    buf_bytes: usize,
    pub active: AtomicBool,
    kinds: Vec<CUpti_ActivityKind>,
    cb_ns: AtomicU64,
    nrec: AtomicU64,
    dropped: AtomicU64,
    nbuf: AtomicU64,
}

static ENGINE: OnceLock<Engine> = OnceLock::new();

fn unix_ns() -> u64 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0) }

fn debug() -> bool { static D: OnceLock<bool> = OnceLock::new(); *D.get_or_init(|| std::env::var_os("FTA_TRACE_DEBUG").is_some()) }

pub(crate) fn engine() -> Option<&'static Engine> { ENGINE.get() }

pub(crate) fn kinds_for(cfg: &Cfg) -> Vec<CUpti_ActivityKind> {
    let mut v = vec![];
    if cfg.kernels { v.push(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL); }
    if cfg.memory { v.extend([CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMCPY2, CUPTI_ACTIVITY_KIND_MEMSET]); }
    if cfg.sync { v.push(CUPTI_ACTIVITY_KIND_SYNCHRONIZATION); }
    if cfg.runtime_api { v.push(CUPTI_ACTIVITY_KIND_RUNTIME); v.push(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION); }
    if cfg.driver_api { v.push(CUPTI_ACTIVITY_KIND_DRIVER); }
    if cfg.nvtx { v.push(CUPTI_ACTIVITY_KIND_MARKER); }
    if cfg.overhead { v.push(CUPTI_ACTIVITY_KIND_OVERHEAD); }
    v
}

unsafe extern "C" fn buf_requested(buffer: *mut *mut u8, size: *mut usize, max_recs: *mut usize) {
    let e = ENGINE.get().unwrap();
    let p = e.pool.lock().unwrap().pop().unwrap_or_else(|| {
        std::alloc::alloc(std::alloc::Layout::from_size_align(e.buf_bytes, 8).unwrap()) as usize
    });
    *buffer = p as *mut u8;
    *size = e.buf_bytes;
    *max_recs = 0;
}

unsafe extern "C" fn buf_completed(ctx: CUcontext, stream: u32, buffer: *mut u8, _size: usize, valid: usize) {
    let t = Instant::now();
    let e = ENGINE.get().unwrap();
    {
        let mut w = e.w.lock().unwrap();
        let w = &mut *w;
        w.recs.clear();
        let mut rec: *mut CUpti_Activity = std::ptr::null_mut();
        while valid > 0 && e.cupti.cuptiActivityGetNextRecord(buffer, valid, &mut rec) == CUPTI_SUCCESS {
            if let Some(r) = encode(rec, &mut w.it) { w.recs.push(r); }
        }
        let mut dropped = 0usize;
        e.cupti.cuptiActivityGetNumDroppedRecords(ctx, stream, &mut dropped);
        e.dropped.fetch_add(dropped as u64, Relaxed);
        let side_frames = take_side(w);
        e.nrec.fetch_add(w.recs.len() as u64, Relaxed);
        e.nbuf.fetch_add(1, Relaxed);
        w.frame.clear();
        if !w.it.pending.is_empty() { format::frame(&mut w.frame, format::TAG_STR, &w.it.pending); w.it.pending.clear(); }
        if !w.recs.is_empty() { format::recs_frame(&mut w.frame, &w.recs); }
        w.frame.extend_from_slice(&side_frames);
        if debug() { eprintln!("fta-gpu-trace: buffer {} bytes, {} records", valid, w.recs.len()); }
        let cb = e.cb_ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed) + t.elapsed().as_nanos() as u64;
        let st = Stats { ts: e.cupti.timestamp(), callback_ns: cb, records: e.nrec.load(Relaxed), dropped: e.dropped.load(Relaxed), buffers: e.nbuf.load(Relaxed) };
        format::stats_frame(&mut w.frame, &st);
        let Writer { out, frame, .. } = w;
        out.write(frame);
        out.flush(); // streaming: frame visible to a tailing reader immediately
    }
    if !buffer.is_null() { e.pool.lock().unwrap().push(buffer as usize); }
}

unsafe extern "C" fn resource_cb(_u: *mut std::os::raw::c_void, domain: CUpti_CallbackDomain, cbid: CUpti_CallbackId, d: *const std::os::raw::c_void) {
    let Some(e) = ENGINE.get() else { return };
    if domain == CUPTI_CB_DOMAIN_RESOURCE {
        if cbid == CUPTI_CBID_RESOURCE_CONTEXT_DESTROY_STARTING as u32 { e.flush(true); return; }
        crate::hooks::resource(&e.cupti, cbid, d as *const CUpti_ResourceData);
    } else {
        crate::hooks::api(&e.cupti, e.active.load(Relaxed), domain, cbid, d as *const CUpti_CallbackData);
    }
}

/// Move queued hook records/frames into the writer (resolving API names); returns raw frames
/// to append after the records frame.
fn take_side(w: &mut Writer) -> Vec<u8> {
    let side = std::mem::take(&mut *crate::hooks::SIDE.lock().unwrap());
    for mut r in side.recs {
        if r.kind == kind::MEM { r.name = w.it.api(r.src as u32, r.regs); r.regs = 0; }
        w.recs.push(r);
    }
    side.frames
}

pub(crate) fn init(cfg: &Cfg, out: Out) -> Result<&'static Engine, String> {
    if let Some(e) = ENGINE.get() { return Ok(e); }
    let cupti = Cupti::load().map_err(|e| e.to_string())?;
    let mut w = Writer { out, it: Interner::new(Some(cupti.clone())), recs: Vec::with_capacity(cfg.buffer_bytes / 64), frame: Vec::with_capacity(cfg.buffer_bytes) };
    let mut hdr = Vec::new();
    format::header_frame(&mut hdr, &format::Header { version: 1, pid: std::process::id(), cupti_ts: cupti.timestamp(), unix_ns: unix_ns(), cupti_version: cupti.version().unwrap_or(0) });
    w.out.write(&hdr);
    w.out.flush();
    let e = Engine { cupti, w: Mutex::new(w), pool: Mutex::new(Vec::new()), buf_bytes: cfg.buffer_bytes, active: AtomicBool::new(false), kinds: kinds_for(cfg),
        cb_ns: AtomicU64::new(0), nrec: AtomicU64::new(0), dropped: AtomicU64::new(0), nbuf: AtomicU64::new(0) };
    let _ = ENGINE.set(e);
    let e = ENGINE.get().unwrap();
    unsafe {
        let c = &e.cupti;
        c.check("cuptiActivityRegisterCallbacks", c.cuptiActivityRegisterCallbacks(Some(buf_requested), Some(buf_completed))).map_err(|e| e.to_string())?;
        c.cuptiSetThreadIdType(CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM);
        // Hardware event-system (HES) kernel timestamps on Blackwell+: lower overhead and the
        // same timing source Nsight Systems uses. Must precede context creation; ignored if unsupported.
        if cfg.hw_trace {
            let r = c.cuptiActivityEnableHWTrace(1);
            if debug() { eprintln!("fta-gpu-trace: HW trace -> {}", c.error_string(r)); }
        }
        // Callback API: flush on context teardown (runs from cudart's exit handler, before DLL
        // unload / loader lock, so CUPTI can still deliver buffers).
        let mut sub: CUpti_SubscriberHandle = std::ptr::null_mut();
        if c.cuptiSubscribe(&mut sub, Some(resource_cb), std::ptr::null_mut()) == CUPTI_SUCCESS {
            c.cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_DESTROY_STARTING as u32);
            crate::hooks::enable(c, sub);
        }
        c.cuptiActivityEnable(CUPTI_ACTIVITY_KIND_DEVICE);
        c.cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONTEXT);
        if cfg.flush_ms > 0 { c.cuptiActivityFlushPeriod(cfg.flush_ms); }
    }
    crate::hooks::calib(&e.cupti);
    e.drain_side();
    Ok(e)
}

impl Engine {
    fn state(&self, active: bool, ts: u64) {
        let mut f = Vec::new();
        format::state_frame(&mut f, &StateChange { ts, active });
        let mut w = self.w.lock().unwrap();
        w.out.write(&f);
        w.out.flush();
    }
    pub fn enable(&self) -> Result<(), String> {
        if self.active.swap(true, Relaxed) { return Ok(()); }
        // window starts before the first kind is enabled (records may appear from that point)
        let ts = self.cupti.timestamp();
        for &k in &self.kinds {
            let r = unsafe { self.cupti.cuptiActivityEnable(k) };
            if r != CUPTI_SUCCESS && r != CUPTI_ERROR_NOT_COMPATIBLE { return Err(format!("cuptiActivityEnable({k}): {}", self.cupti.error_string(r))); }
        }
        crate::hooks::calib(&self.cupti);
        self.state(true, ts);
        Ok(())
    }
    pub fn disable(&self) {
        if !self.active.swap(false, Relaxed) { return; }
        for &k in &self.kinds { unsafe { self.cupti.cuptiActivityDisable(k) }; }
        let ts = self.cupti.timestamp();
        crate::hooks::snapshot(&self.cupti, crate::hooks::SNAP_WINDOW_END);
        crate::hooks::calib(&self.cupti);
        self.flush(true);
        self.state(false, ts);
    }
    pub fn flush(&self, forced: bool) {
        unsafe { self.cupti.cuptiActivityFlushAll(if forced { CUPTI_ACTIVITY_FLAG_FLUSH_FORCED as u32 } else { 0 }) };
        self.drain_side();
    }
    /// Write queued hook records (graphs, allocations, ops, snapshots, calibration) now.
    pub fn drain_side(&self) {
        let mut w = self.w.lock().unwrap();
        let w = &mut *w;
        w.recs.clear();
        let side = take_side(w);
        if !w.recs.is_empty() || !side.is_empty() {
            w.frame.clear();
            if !w.it.pending.is_empty() { format::frame(&mut w.frame, format::TAG_STR, &w.it.pending); w.it.pending.clear(); }
            if !w.recs.is_empty() { format::recs_frame(&mut w.frame, &w.recs); }
            w.frame.extend_from_slice(&side);
            let Writer { out, frame, .. } = w;
            out.write(frame);
        }
        w.out.flush();
    }
    /// Process-exit path: never block (other threads may be gone, loader lock may be held).
    pub(crate) fn exit_flush(&self) {
        if let Ok(mut w) = self.w.try_lock() { w.out.flush(); }
    }
    pub(crate) fn take_mem(&self) -> Vec<u8> {
        let mut w = self.w.lock().unwrap();
        match &mut w.out { Out::Mem(v) => std::mem::take(v), Out::File(_) => Vec::new() }
    }
    pub fn stats(&self) -> Stats {
        Stats { ts: self.cupti.timestamp(), callback_ns: self.cb_ns.load(Relaxed), records: self.nrec.load(Relaxed), dropped: self.dropped.load(Relaxed), buffers: self.nbuf.load(Relaxed) }
    }
}
