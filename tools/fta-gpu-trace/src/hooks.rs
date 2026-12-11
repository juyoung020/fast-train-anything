//! Callback-API hooks of the injection library (rare events only, never per kernel launch):
//! - CUDA graph topology (resource domain: graph / node / edge / exec created, clones) — always on,
//!   so graphs captured before a trace window are still known;
//! - `cudaGraphLaunch` (runtime): exec id + correlation id of every graph launch (window only);
//! - device allocations (runtime cudaMalloc/cudaFree/Async/Managed, driver cuMemAlloc/cuMemFree):
//!   a live-segment map that is always on, events in the window, and a segment snapshot written the
//!   moment an allocation fails (OOM), at window end and on the `memsnap` control command;
//! - ops (`fta_op_begin` / `fta_op_end`, exported C ABI): CUPTI external correlation push/pop, so
//!   every CUDA API call inside an op is linked to it, plus a caller stack / shape payload.
//!
//! Records go into a side buffer that the engine writes with the next frame (`engine::drain_side`).
use crate::format::{self, kind, RawRec};
use cupti_sys::*;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::os::raw::{c_char, c_void};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

#[derive(Default)]
pub(crate) struct Side { pub recs: Vec<RawRec>, pub frames: Vec<u8> }
pub(crate) static SIDE: Mutex<Side> = Mutex::new(Side { recs: Vec::new(), frames: Vec::new() });

#[derive(Default)]
struct MemState { live: HashMap<u64, (u64, u64)>, bytes: u64, peak: u64, last_oom: (u64, u64) }
static MEM: Mutex<Option<MemState>> = Mutex::new(None);
static OP_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static RT_DEPTH: Cell<u32> = const { Cell::new(0) };
    static OPS: RefCell<Vec<(u64, u64, String, Vec<u8>, bool)>> = const { RefCell::new(Vec::new()) };
}

pub const SNAP_OOM: u8 = 1;
pub const SNAP_WINDOW_END: u8 = 2;
pub const SNAP_REQUEST: u8 = 3;
const SNAP_MAX_SEGMENTS: usize = 4096;

// runtime / driver parameter structs (generated_cuda_runtime_api_meta.h / generated_cuda_meta.h)
#[repr(C)] struct RtMalloc { dev_ptr: *mut *mut c_void, size: usize }
#[repr(C)] struct RtFree { dev_ptr: *mut c_void }
#[repr(C)] struct RtGraphLaunch { exec: CUgraphExec, _stream: *mut c_void }
#[repr(C)] struct DrvAlloc { dptr: *mut u64, size: usize }
#[repr(C)] struct DrvFree { dptr: u64 }

mod rt {
    pub const MALLOC: u32 = 20; pub const MALLOC_PITCH: u32 = 21; pub const FREE: u32 = 22; pub const MALLOC_MANAGED: u32 = 206;
    pub const GRAPH_LAUNCH: u32 = 311; pub const GRAPH_LAUNCH_PTSZ: u32 = 312;
    pub const MALLOC_ASYNC: u32 = 373; pub const MALLOC_ASYNC_PTSZ: u32 = 374; pub const FREE_ASYNC: u32 = 375; pub const FREE_ASYNC_PTSZ: u32 = 376;
    pub const ALL: &[u32] = &[MALLOC, MALLOC_PITCH, FREE, MALLOC_MANAGED, GRAPH_LAUNCH, GRAPH_LAUNCH_PTSZ, MALLOC_ASYNC, MALLOC_ASYNC_PTSZ, FREE_ASYNC, FREE_ASYNC_PTSZ];
}
mod drv {
    pub const ALLOC: u32 = 243; pub const FREE: u32 = 245; pub const ALLOC_MANAGED: u32 = 371;
    pub const ALLOC_ASYNC: u32 = 598; pub const ALLOC_ASYNC_PTSZ: u32 = 599; pub const FREE_ASYNC: u32 = 600; pub const FREE_ASYNC_PTSZ: u32 = 601;
    pub const ALL: &[u32] = &[ALLOC, FREE, ALLOC_MANAGED, ALLOC_ASYNC, ALLOC_ASYNC_PTSZ, FREE_ASYNC, FREE_ASYNC_PTSZ];
}

pub(crate) fn thread_id() -> u64 { fta_instr::zone::thread_id() }

/// Enable the callback ids on the engine's subscriber.
pub(crate) unsafe fn enable(c: &Cupti, sub: CUpti_SubscriberHandle) {
    for cb in [CUPTI_CBID_RESOURCE_GRAPH_CREATED, CUPTI_CBID_RESOURCE_GRAPH_CLONED, CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED,
        CUPTI_CBID_RESOURCE_GRAPHNODE_DEPENDENCY_CREATED, CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATED] {
        c.cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RESOURCE, cb as u32);
    }
    for &cb in rt::ALL { c.cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RUNTIME_API, cb); }
    for &cb in drv::ALL { c.cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_DRIVER_API, cb); }
    *MEM.lock().unwrap() = Some(MemState::default());
}

fn push(r: RawRec) { SIDE.lock().unwrap().recs.push(r); }

fn node_kind(t: i32) -> u8 { (t.clamp(0, 250)) as u8 }
pub fn node_kind_name(t: u8) -> &'static str {
    match t { 0 => "kernel", 1 => "memcpy", 2 => "memset", 3 => "host", 4 => "graph", 5 => "empty", 6 => "wait_event", 7 => "event_record", 8 => "ext_sema_signal", 9 => "ext_sema_wait", 10 => "mem_alloc", 11 => "mem_free", 12 => "batch_mem_op", 13 => "conditional", _ => "other" }
}

pub(crate) unsafe fn resource(c: &Cupti, cbid: u32, d: *const CUpti_ResourceData) {
    if d.is_null() || (*d).resourceDescriptor.is_null() { return; }
    let g = &*((*d).resourceDescriptor as *const CUpti_GraphData);
    let gid = |h: CUgraph| { let mut id = 0u32; if !h.is_null() { c.cuptiGetGraphId(h, &mut id); } id };
    let nid = |h: CUgraphNode| { let mut id = 0u64; if !h.is_null() { c.cuptiGetGraphNodeId(h, &mut id); } id };
    let mut r = RawRec { kind: kind::GRAPH, start: c.timestamp(), ..Default::default() };
    match cbid {
        x if x == CUPTI_CBID_RESOURCE_GRAPH_CREATED as u32 => { r.sub = 1; r.y = gid(g.graph) as u64; }
        x if x == CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED as u32 => { r.sub = 2; r.y = gid(g.graph) as u64; r.x = nid(g.node); r.src = node_kind(g.nodeType); }
        x if x == CUPTI_CBID_RESOURCE_GRAPHNODE_DEPENDENCY_CREATED as u32 => { r.sub = 3; r.y = gid(g.graph) as u64; r.x = nid(g.node); r.end = nid(g.dependency); }
        x if x == CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATED as u32 => { r.sub = 4; r.y = gid(g.graph) as u64; let mut e = 0u32; if !g.graphExec.is_null() { c.cuptiGetGraphExecId(g.graphExec, &mut e); } r.x = e as u64; }
        x if x == CUPTI_CBID_RESOURCE_GRAPH_CLONED as u32 => { r.sub = 5; r.y = gid(g.graph) as u64; r.end = gid(g.originalGraph) as u64; }
        x if x == CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED as u32 => { r.sub = 6; r.y = gid(g.graph) as u64; r.x = nid(g.node); r.end = nid(g.originalNode); r.src = node_kind(g.nodeType); }
        _ => return,
    }
    r.block[0] = thread_id() as u32;
    push(r);
}

fn mem_event(c: &Cupti, active: bool, sub: u8, addr: u64, bytes: u64, domain: u8, cbid: u32, corr: u32) {
    let ts = c.timestamp();
    let mut guard = MEM.lock().unwrap();
    let Some(m) = guard.as_mut() else { return };
    match sub {
        1 => { if m.live.insert(addr, (bytes, ts)).is_none() { m.bytes += bytes; m.peak = m.peak.max(m.bytes); } }
        2 => { if let Some((b, _)) = m.live.remove(&addr) { m.bytes -= b; } }
        _ => {}
    }
    let oom = sub == 3 && !(m.last_oom.1 == bytes && ts.saturating_sub(m.last_oom.0) < 1_000_000);
    if oom { m.last_oom = (ts, bytes); }
    let snap = if oom { Some(snapshot_frame(m, ts, SNAP_OOM, bytes)) } else { None };
    drop(guard);
    let mut s = SIDE.lock().unwrap();
    if active || sub == 3 {
        s.recs.push(RawRec { kind: kind::MEM, sub, src: domain, x: addr, y: bytes, start: ts, end: thread_id(), corr, regs: cbid, ..Default::default() });
    }
    if let Some(f) = snap { s.frames.extend_from_slice(&f); }
}

fn snapshot_frame(m: &MemState, ts: u64, reason: u8, requested: u64) -> Vec<u8> {
    let mut segs: Vec<(u64, u64, u64)> = m.live.iter().map(|(a, (b, t))| (*a, *b, *t)).collect();
    segs.sort_by_key(|s| std::cmp::Reverse(s.1));
    segs.truncate(SNAP_MAX_SEGMENTS);
    let mut p = Vec::with_capacity(48 + segs.len() * 24);
    for v in [ts, requested, m.bytes, m.live.len() as u64, m.peak] { p.extend_from_slice(&v.to_le_bytes()); }
    p.push(reason);
    p.extend_from_slice(&(segs.len() as u32).to_le_bytes());
    for (a, b, t) in segs { for v in [a, b, t] { p.extend_from_slice(&v.to_le_bytes()); } }
    let mut f = Vec::new();
    format::frame(&mut f, format::TAG_MEMSNAP, &p);
    f
}

/// Queue a live-segment snapshot (window end / on request).
pub(crate) fn snapshot(c: &Cupti, reason: u8) {
    let ts = c.timestamp();
    let guard = MEM.lock().unwrap();
    let Some(m) = guard.as_ref() else { return };
    let f = snapshot_frame(m, ts, reason, 0);
    drop(guard);
    SIDE.lock().unwrap().frames.extend_from_slice(&f);
}

/// Queue a clock calibration frame: (tsc, host ns, CUPTI ns), tightest of a few brackets.
pub(crate) fn calib(c: &Cupti) {
    let mut best = (u64::MAX, 0u64, 0u64, 0u64);
    for _ in 0..8 {
        let a = fta_instr::clock::rdtsc();
        let h = fta_instr::clock::host_ns();
        let t = c.timestamp();
        let b = fta_instr::clock::rdtsc();
        if b - a < best.0 { best = (b - a, a + (b - a) / 2, h, t); }
    }
    let mut p = Vec::with_capacity(24);
    for v in [best.1, best.2, best.3] { p.extend_from_slice(&v.to_le_bytes()); }
    let mut s = SIDE.lock().unwrap();
    let f = &mut s.frames;
    format::frame(f, format::TAG_CALIB, &p);
}

pub(crate) unsafe fn api(c: &Cupti, active: bool, domain: CUpti_CallbackDomain, cbid: u32, d: *const CUpti_CallbackData) {
    if d.is_null() { return; }
    let d = &*d;
    let enter = d.callbackSite == CUPTI_API_ENTER;
    let ret = if d.functionReturnValue.is_null() { 0 } else { *(d.functionReturnValue as *const i32) };
    if domain == CUPTI_CB_DOMAIN_RUNTIME_API {
        if cbid == rt::GRAPH_LAUNCH || cbid == rt::GRAPH_LAUNCH_PTSZ {
            if enter && active {
                let p = &*(d.functionParams as *const RtGraphLaunch);
                let mut e = 0u32;
                if !p.exec.is_null() { c.cuptiGetGraphExecId(p.exec, &mut e); }
                push(RawRec { kind: kind::GRAPH_LAUNCH, corr: d.correlationId, x: e as u64, start: c.timestamp(), y: thread_id(), ..Default::default() });
            }
            return;
        }
        // allocation APIs: the runtime calls the driver internally; count the runtime call only
        if enter { RT_DEPTH.with(|x| x.set(x.get() + 1)); return; }
        RT_DEPTH.with(|x| x.set(x.get().saturating_sub(1)));
        match cbid {
            rt::FREE | rt::FREE_ASYNC | rt::FREE_ASYNC_PTSZ => {
                let p = &*(d.functionParams as *const RtFree);
                if ret == 0 && !p.dev_ptr.is_null() { mem_event(c, active, 2, p.dev_ptr as u64, 0, 2, cbid, d.correlationId); }
            }
            _ => {
                let p = &*(d.functionParams as *const RtMalloc);
                let size = if cbid == rt::MALLOC_PITCH { 0 } else { p.size };
                if ret == 0 { let a = if p.dev_ptr.is_null() { 0 } else { *p.dev_ptr as u64 }; if a != 0 { mem_event(c, active, 1, a, size as u64, 2, cbid, d.correlationId); } }
                else if ret == 2 /* cudaErrorMemoryAllocation */ { mem_event(c, active, 3, 0, size as u64, 2, cbid, d.correlationId); }
            }
        }
    } else if domain == CUPTI_CB_DOMAIN_DRIVER_API {
        if enter || RT_DEPTH.with(|x| x.get()) > 0 { return; }
        match cbid {
            drv::FREE | drv::FREE_ASYNC | drv::FREE_ASYNC_PTSZ => {
                let p = &*(d.functionParams as *const DrvFree);
                if ret == 0 && p.dptr != 0 { mem_event(c, active, 2, p.dptr, 0, 1, cbid, d.correlationId); }
            }
            _ => {
                let p = &*(d.functionParams as *const DrvAlloc);
                if ret == 0 { let a = if p.dptr.is_null() { 0 } else { *p.dptr }; if a != 0 { mem_event(c, active, 1, a, p.size as u64, 1, cbid, d.correlationId); } }
                else if ret == 2 /* CUDA_ERROR_OUT_OF_MEMORY */ { mem_event(c, active, 3, 0, p.size as u64, 1, cbid, d.correlationId); }
            }
        }
    }
}

// ------------------------------------------------------------------ op C ABI

/// Begin an op on this thread. `payload` (may be null) is the caller-stack/shape blob described
/// in `include/fta_ops.h`. Returns the op id (0 when no trace window is active: nothing recorded).
/// # Safety
/// `name` must be null or NUL-terminated; `payload` must be null or point to `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn fta_op_begin(name: *const c_char, payload: *const u8, len: u32) -> u64 {
    let Some(e) = crate::engine::engine() else { return 0 };
    if !e.active.load(Relaxed) { return 0; }
    let id = OP_ID.fetch_add(1, Relaxed);
    let pushed = e.cupti.cuptiActivityPushExternalCorrelationId(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, id) == CUPTI_SUCCESS;
    let n = if name.is_null() { String::new() } else { std::ffi::CStr::from_ptr(name).to_string_lossy().into_owned() };
    let p = if payload.is_null() || len == 0 { Vec::new() } else { std::slice::from_raw_parts(payload, len as usize).to_vec() };
    let t = e.cupti.timestamp();
    OPS.with(|o| o.borrow_mut().push((id, t, n, p, pushed)));
    id
}

/// End the op `id` (ops nest per thread; ending an outer op also ends the ones inside it).
#[no_mangle]
pub extern "C" fn fta_op_end(id: u64) {
    if id == 0 { return; }
    let Some(e) = crate::engine::engine() else { return };
    let t = e.cupti.timestamp();
    let tid = thread_id();
    OPS.with(|o| {
        let mut o = o.borrow_mut();
        while let Some((oid, start, name, payload, pushed)) = o.pop() {
            if pushed { let mut last = 0u64; unsafe { e.cupti.cuptiActivityPopExternalCorrelationId(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, &mut last) }; }
            let mut p = Vec::with_capacity(48 + name.len() + payload.len());
            for v in [oid, start, t, tid] { p.extend_from_slice(&v.to_le_bytes()); }
            p.extend_from_slice(&(name.len() as u32).to_le_bytes()); p.extend_from_slice(name.as_bytes());
            p.extend_from_slice(&(payload.len() as u32).to_le_bytes()); p.extend_from_slice(&payload);
            format::frame(&mut SIDE.lock().unwrap().frames, format::TAG_OP, &p);
            if oid == id { break; }
        }
    });
}
