//! Zone API: `zone_begin(&LOC)` / `zone_end()` record `(rdtsc, static location)` into a
//! per-thread single-producer/single-consumer ring. A collector thread drains all rings every
//! 5 ms into a binary file (`FTA_ZONE_OUT`), converts nothing on the hot path, and writes
//! location strings once per location (Tracy-style static source locations).
//!
//! Hot path (enabled): one relaxed load of the global state, one TLS load, `rdtsc`, a 16-byte
//! store and a release store of the ring head. When the ring is full the event is dropped and
//! counted; the collector then writes a RESET marker so the reader closes that thread's open
//! zones instead of mismatching begin/end pairs.
//!
//! Disabled (no `FTA_ZONE_OUT` and no [`start`]): one relaxed load and a branch.
//!
//! File: frames `[tag u32][len u32][payload]`, see the `TAG_*` constants and [`read`].
use crate::clock::{self, Pair, TscCal};
use fta_prof_model::Zone;
use std::cell::{Cell, UnsafeCell};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::{Mutex, OnceLock};

/// Static source location of a zone (one per call site; its address is the location id).
#[repr(C)]
pub struct Loc {
    pub name: *const c_char,
    pub file: *const c_char,
    pub line: u32,
}
unsafe impl Sync for Loc {}

pub const MAGIC: &[u8; 8] = b"FTAZN001";
pub const TAG_HDR: u32 = 0;
pub const TAG_LOC: u32 = 1;
pub const TAG_EVT: u32 = 2;
pub const TAG_CAL: u32 = 3;
pub const TAG_RESET: u32 = 4;
const END: u64 = 1 << 63;

const CAP: usize = 1 << 17; // events per thread (16 B each, 2 MiB); drained every 5 ms
const MASK: usize = CAP - 1;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Ev { a: u64, b: u64 }

#[repr(C, align(64))]
struct Ring {
    head: AtomicUsize,
    _p0: [u8; 56],
    tail: AtomicUsize,
    dropped: AtomicU64,
    tid: u64,
    buf: Box<[UnsafeCell<Ev>]>,
}
unsafe impl Sync for Ring {}

const OFF: u8 = 0;
const ON: u8 = 1;
const UNINIT: u8 = 2;
static STATE: AtomicU8 = AtomicU8::new(UNINIT);
/// Coarse clock mode (`FTA_ZONE_CLOCK=coarse`): a ticker thread publishes the TSC every
/// ~`FTA_ZONE_TICK_NS` (default 1000) and zones read that shared word instead of executing
/// `rdtsc` (microcoded, ~6.7 ns on Zen 5). Cheaper per zone, at tick resolution and one busy core.
static COARSE: AtomicU8 = AtomicU8::new(0);
#[repr(align(128))]
struct Tick(AtomicU64);
static TICK: Tick = Tick(AtomicU64::new(0));

#[inline(always)]
fn now() -> u64 { if COARSE.load(Relaxed) != 0 { TICK.0.load(Relaxed) } else { clock::rdtsc() } }

/// Switch to the coarse clock (spawns the ticker once). Returns the tick period in TSC ticks.
pub fn use_coarse_clock(tick_ns: u64) -> u64 {
    static STARTED: OnceLock<u64> = OnceLock::new();
    let period = *STARTED.get_or_init(|| {
        let hz = TscCal::quick(2.0).tsc_hz();
        let period = ((tick_ns as f64) * hz / 1e9).max(1.0) as u64;
        TICK.0.store(clock::rdtsc(), Relaxed);
        let _ = std::thread::Builder::new().name("fta-zone-tick".into()).spawn(move || loop {
            let t = clock::rdtsc();
            TICK.0.store(t, Relaxed);
            while clock::rdtsc().wrapping_sub(t) < period { std::hint::spin_loop(); }
            if STATE.load(Relaxed) == OFF && COARSE.load(Relaxed) == 0 { return; }
        });
        period
    });
    COARSE.store(1, Relaxed);
    period
}
/// Back to exact per-event `rdtsc`.
pub fn use_exact_clock() { COARSE.store(0, Relaxed); }
static RINGS: Mutex<Vec<&'static Ring>> = Mutex::new(Vec::new());
static COLLECTOR: OnceLock<Collector> = OnceLock::new();

thread_local! { static TL: Cell<*const Ring> = const { Cell::new(std::ptr::null()) }; }

struct Collector {
    out: Mutex<Out>,
    max_bytes: u64,
}
struct Out { w: std::io::BufWriter<std::fs::File>, written: u64, seen: HashSet<u64>, last_dropped: HashMap<u64, u64>, overflow: HashMap<u64, u64>, cal: TscCal, last_pair: std::time::Instant, frame: Vec<u8> }

pub fn thread_id() -> u64 {
    #[cfg(windows)]
    { extern "system" { fn GetCurrentThreadId() -> u32; } unsafe { GetCurrentThreadId() as u64 } }
    #[cfg(target_os = "linux")]
    { extern "C" { fn syscall(n: i64, ...) -> i64; } unsafe { syscall(186) as u64 } }
    #[cfg(not(any(windows, target_os = "linux")))]
    { 0 }
}

#[cold]
fn register() -> *const Ring {
    let buf: Vec<UnsafeCell<Ev>> = (0..CAP).map(|_| UnsafeCell::new(Ev::default())).collect();
    let r: &'static Ring = Box::leak(Box::new(Ring { head: AtomicUsize::new(0), _p0: [0; 56], tail: AtomicUsize::new(0), dropped: AtomicU64::new(0), tid: thread_id(), buf: buf.into_boxed_slice() }));
    RINGS.lock().unwrap().push(r);
    TL.with(|c| c.set(r));
    r
}

#[cold]
fn lazy_init() -> bool {
    match std::env::var_os("FTA_ZONE_OUT") {
        Some(p) if !p.is_empty() => start(Path::new(&p)).is_ok(),
        _ => { let _ = STATE.compare_exchange(UNINIT, OFF, Relaxed, Relaxed); false }
    }
}

#[inline(always)]
fn enabled() -> bool {
    match STATE.load(Relaxed) { ON => true, OFF => false, _ => lazy_init() }
}

#[inline(always)]
fn push(a: u64, b: u64) {
    let mut r = TL.with(|c| c.get());
    if r.is_null() { r = register(); }
    // SAFETY: rings are leaked ('static) and only this thread produces into its ring.
    let r = unsafe { &*r };
    let h = r.head.load(Relaxed);
    if h.wrapping_sub(r.tail.load(Acquire)) >= CAP { r.dropped.store(r.dropped.load(Relaxed) + 1, Relaxed); return; } // single producer: no locked RMW
    unsafe { *r.buf.get_unchecked(h & MASK).get() = Ev { a, b }; }
    r.head.store(h.wrapping_add(1), Release);
}

/// Begin a zone at a static location.
#[inline(always)]
pub fn zone_begin(loc: &'static Loc) {
    if enabled() { push(now(), loc as *const Loc as u64); }
}
/// End the innermost open zone of this thread.
#[inline(always)]
pub fn zone_end() {
    if enabled() { push(now() | END, 0); }
}

/// RAII guard returned by [`zone!`](crate::zone).
pub struct ZoneGuard(());
impl ZoneGuard {
    #[inline(always)]
    pub fn new(loc: &'static Loc) -> ZoneGuard { zone_begin(loc); ZoneGuard(()) }
}
impl Drop for ZoneGuard { #[inline(always)] fn drop(&mut self) { zone_end(); } }

/// `let _z = fta_instr::zone!("name");` — zone until end of scope.
#[macro_export]
macro_rules! zone {
    ($name:literal) => {{
        static LOC: $crate::zone::Loc = $crate::zone::Loc { name: concat!($name, "\0").as_ptr() as *const ::std::os::raw::c_char, file: concat!(file!(), "\0").as_ptr() as *const ::std::os::raw::c_char, line: line!() };
        $crate::zone::ZoneGuard::new(&LOC)
    }};
}

fn frame(v: &mut Vec<u8>, tag: u32, p: &[u8]) { v.extend_from_slice(&tag.to_le_bytes()); v.extend_from_slice(&(p.len() as u32).to_le_bytes()); v.extend_from_slice(p); }
fn cal_payload(p: &Pair) -> Vec<u8> { let mut v = Vec::with_capacity(24); for x in [p.tsc, p.ns, p.width] { v.extend_from_slice(&x.to_le_bytes()); } v }

/// Start recording into `path` (also done lazily from `FTA_ZONE_OUT`). Spawns the collector.
pub fn start(path: &Path) -> std::io::Result<()> {
    if COLLECTOR.get().is_some() { STATE.store(ON, Release); return Ok(()); }
    let f = std::fs::File::create(path)?;
    let cal = TscCal::quick(4.0);
    let mut hdr = Vec::new();
    let mut p = MAGIC.to_vec();
    p.extend_from_slice(&std::process::id().to_le_bytes());
    p.extend_from_slice(&(cal.calib_us as u64).to_le_bytes());
    frame(&mut hdr, TAG_HDR, &p);
    for pr in &cal.pairs { frame(&mut hdr, TAG_CAL, &cal_payload(pr)); }
    let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
    w.write_all(&hdr)?;
    w.flush()?;
    let max_mb: u64 = std::env::var("FTA_ZONE_MAX_MB").ok().and_then(|s| s.parse().ok()).unwrap_or(512);
    let c = Collector { out: Mutex::new(Out { w, written: hdr.len() as u64, seen: HashSet::new(), last_dropped: HashMap::new(), overflow: HashMap::new(), cal, last_pair: std::time::Instant::now(), frame: Vec::with_capacity(1 << 20) }), max_bytes: max_mb << 20 };
    if COLLECTOR.set(c).is_err() { STATE.store(ON, Release); return Ok(()); }
    if std::env::var("FTA_ZONE_CLOCK").as_deref() == Ok("coarse") {
        use_coarse_clock(std::env::var("FTA_ZONE_TICK_NS").ok().and_then(|s| s.parse().ok()).unwrap_or(1000));
    }
    STATE.store(ON, Release);
    std::thread::Builder::new().name("fta-zone-collector".into()).spawn(|| loop {
        std::thread::sleep(std::time::Duration::from_millis(5));
        drain(false);
    })?;
    extern "C" fn at_exit() { drain(true); }
    extern "C" { fn atexit(cb: extern "C" fn()) -> std::os::raw::c_int; }
    unsafe { atexit(at_exit) };
    Ok(())
}

/// Stop recording new zones (rings keep their contents until the next drain).
pub fn stop() { STATE.store(OFF, Release); }

/// Drain all rings to the file now.
pub fn flush() { drain(false); }

unsafe fn cstr(p: *const c_char) -> String { if p.is_null() { String::new() } else { std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned() } }

fn drain(exiting: bool) {
    let Some(c) = COLLECTOR.get() else { return };
    let mut o = if exiting { match c.out.try_lock() { Ok(o) => o, Err(_) => return } } else { c.out.lock().unwrap() };
    let rings: Vec<&'static Ring> = if exiting { match RINGS.try_lock() { Ok(r) => r.clone(), Err(_) => return } } else { RINGS.lock().unwrap().clone() };
    let o = &mut *o;
    o.frame.clear();
    let full = o.written >= c.max_bytes;
    for r in rings {
        let h = r.head.load(Acquire);
        let t = r.tail.load(Relaxed);
        let n = h.wrapping_sub(t);
        if n > 0 && !full {
            // new locations first (their strings precede the events that reference them)
            for i in 0..n {
                let e = unsafe { *r.buf[(t.wrapping_add(i)) & MASK].get() };
                if e.a & END == 0 && o.seen.insert(e.b) {
                    let l = unsafe { &*(e.b as *const Loc) };
                    let (name, file) = unsafe { (cstr(l.name), cstr(l.file)) };
                    let mut p = Vec::with_capacity(24 + name.len() + file.len());
                    p.extend_from_slice(&e.b.to_le_bytes());
                    p.extend_from_slice(&l.line.to_le_bytes());
                    p.extend_from_slice(&(name.len() as u32).to_le_bytes()); p.extend_from_slice(name.as_bytes());
                    p.extend_from_slice(&(file.len() as u32).to_le_bytes()); p.extend_from_slice(file.as_bytes());
                    frame(&mut o.frame, TAG_LOC, &p);
                }
            }
            o.frame.extend_from_slice(&TAG_EVT.to_le_bytes());
            o.frame.extend_from_slice(&((12 + n * 16) as u32).to_le_bytes());
            o.frame.extend_from_slice(&r.tid.to_le_bytes());
            o.frame.extend_from_slice(&(n as u32).to_le_bytes());
            for i in 0..n {
                let e = unsafe { *r.buf[(t.wrapping_add(i)) & MASK].get() };
                o.frame.extend_from_slice(&e.a.to_le_bytes());
                o.frame.extend_from_slice(&e.b.to_le_bytes());
            }
        }
        r.tail.store(h, Release);
        let d = r.dropped.load(Relaxed) + if full { n as u64 } else { 0 } + o.overflow.get(&r.tid).copied().unwrap_or(0);
        if full && n > 0 { *o.overflow.entry(r.tid).or_insert(0) += n as u64; }
        let last = o.last_dropped.entry(r.tid).or_insert(0);
        if d > *last {
            *last = d;
            let mut p = r.tid.to_le_bytes().to_vec();
            p.extend_from_slice(&d.to_le_bytes());
            frame(&mut o.frame, TAG_RESET, &p);
        }
    }
    if exiting || o.last_pair.elapsed() >= std::time::Duration::from_secs(1) {
        let pr = clock::pair(16);
        o.cal.add(pr);
        o.last_pair = std::time::Instant::now();
        let mut f = std::mem::take(&mut o.frame);
        frame(&mut f, TAG_CAL, &cal_payload(&pr));
        o.frame = f;
    }
    if !o.frame.is_empty() {
        let Out { w, frame, written, .. } = o;
        let _ = w.write_all(frame);
        *written += frame.len() as u64;
    }
    let _ = o.w.flush();
}

// ---------------------------------------------------------------- C ABI

/// C: `void fta_zone_begin(const fta_zone_loc*)` (see include/fta_zone.h).
#[no_mangle]
pub extern "C" fn fta_zone_begin(loc: *const Loc) {
    if enabled() && !loc.is_null() { push(clock::rdtsc(), loc as u64); }
}
#[no_mangle]
pub extern "C" fn fta_zone_end() { zone_end(); }
#[no_mangle]
pub extern "C" fn fta_zone_flush() { flush(); }
/// Start recording into `path` (UTF-8). Returns 0 on success.
#[no_mangle]
pub unsafe extern "C" fn fta_zone_start(path: *const c_char) -> i32 {
    if path.is_null() { return -1; }
    match start(Path::new(&cstr(path))) { Ok(()) => 0, Err(_) => -1 }
}

// ---------------------------------------------------------------- reader

#[derive(Debug, Default, Clone)]
pub struct ZoneFile {
    pub pid: u32,
    pub start_calib_us: u64,
    /// loc id -> (name, file, line)
    pub locs: HashMap<u64, (String, String, u32)>,
    /// per thread: (tsc|END, loc) in order, with RESET markers as (u64::MAX, dropped)
    pub threads: HashMap<u64, Vec<(u64, u64)>>,
    pub cal: Vec<Pair>,
    pub dropped: u64,
}

pub fn read(path: &Path) -> Result<ZoneFile, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&b)
}

fn u32le(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }
fn u64le(b: &[u8], o: usize) -> u64 { u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) }

pub fn parse(b: &[u8]) -> Result<ZoneFile, String> {
    let mut z = ZoneFile::default();
    let mut o = 0;
    let mut got_hdr = false;
    while b.len() - o >= 8 {
        let tag = u32le(b, o);
        let len = u32le(b, o + 4) as usize;
        if b.len() - o - 8 < len { break; } // truncated tail (process killed mid-write)
        let p = &b[o + 8..o + 8 + len];
        o += 8 + len;
        match tag {
            TAG_HDR => { if p.len() < 20 || &p[..8] != MAGIC { return Err("not an fta zone file".into()); } z.pid = u32le(p, 8); z.start_calib_us = u64le(p, 12); got_hdr = true; }
            TAG_LOC if p.len() >= 16 => {
                let id = u64le(p, 0); let line = u32le(p, 8);
                let nl = u32le(p, 12) as usize; let name = String::from_utf8_lossy(&p[16..16 + nl]).into_owned();
                let fl = u32le(p, 16 + nl) as usize; let file = String::from_utf8_lossy(&p[20 + nl..20 + nl + fl]).into_owned();
                z.locs.insert(id, (name, file, line));
            }
            TAG_EVT if p.len() >= 12 => {
                let tid = u64le(p, 0); let n = u32le(p, 8) as usize;
                let v = z.threads.entry(tid).or_default();
                v.reserve(n);
                for i in 0..n.min((p.len() - 12) / 16) { v.push((u64le(p, 12 + i * 16), u64le(p, 20 + i * 16))); }
            }
            TAG_CAL if p.len() >= 24 => z.cal.push(Pair { tsc: u64le(p, 0), ns: u64le(p, 8), width: u64le(p, 16) }),
            TAG_RESET if p.len() >= 16 => { let tid = u64le(p, 0); let d = u64le(p, 8); z.threads.entry(tid).or_default().push((u64::MAX, d)); z.dropped = z.dropped.max(d); }
            _ => {}
        }
    }
    if !got_hdr { return Err("zone file has no header".into()); }
    Ok(z)
}

impl ZoneFile {
    pub fn calibration(&self) -> TscCal { TscCal::fit(&self.cal) }

    /// Match begin/end per thread into zones (host ns via the file's TSC calibration).
    pub fn zones(&self, cal: &TscCal) -> Vec<Zone> {
        let mut out = Vec::new();
        let mut tids: Vec<_> = self.threads.keys().copied().collect();
        tids.sort_unstable();
        for tid in tids {
            let mut stack: Vec<(u64, u64)> = Vec::new();
            for &(a, b) in &self.threads[&tid] {
                if a == u64::MAX { stack.clear(); continue; }
                if a & END == 0 { stack.push((a, b)); continue; }
                let Some((t0, loc)) = stack.pop() else { continue };
                let (name, file, line) = self.locs.get(&loc).cloned().unwrap_or_else(|| (format!("zone@{loc:x}"), String::new(), 0));
                out.push(Zone { name, file, line, thread: tid, start_ns: cal.to_ns(t0), end_ns: cal.to_ns(a & !END), depth: stack.len() as u16 });
            }
        }
        out.sort_by_key(|z| (z.start_ns, z.depth));
        out
    }
}

/// Default output path helper for tools: `<dir>/zones.fzn`.
pub fn default_path(dir: &Path) -> PathBuf { dir.join("zones.fzn") }

#[cfg(test)]
mod tests {
    use super::*;
    // One process-wide collector: a single test exercises start/record/read and the cost bound.
    #[test]
    fn zones_roundtrip_and_cost() {
        let dir = std::env::temp_dir().join(format!("fta-zone-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("z.fzn");
        start(&path).unwrap();
        {
            let _o = crate::zone!("outer");
            for _ in 0..3 { let _i = crate::zone!("inner"); std::hint::black_box(0); }
        }
        let h = std::thread::spawn(|| { let _t = crate::zone!("other-thread"); std::thread::sleep(std::time::Duration::from_millis(2)); });
        h.join().unwrap();
        // cost 1: tight loop of empty zones (fits in the ring: nothing dropped)
        flush();
        let n_tight = 40_000u64;
        let t = std::time::Instant::now();
        for _ in 0..n_tight { let _z = crate::zone!("empty"); }
        let tight = t.elapsed().as_nanos() as f64 / n_tight as f64;
        flush();
        // cost 2: incremental cost around ~100 ns of real work (rate below the drain capacity)
        let n = 1_000_000u64;
        let work = |x: u64| { let mut v = x; for _ in 0..60 { v = std::hint::black_box(v.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)); } v };
        let mut s = 0u64;
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            for i in 0..n { s = s.wrapping_add(work(i ^ s)); }
            let base = t.elapsed().as_nanos() as f64 / n as f64;
            let t = std::time::Instant::now();
            for i in 0..n { let _z = crate::zone!("work"); s = s.wrapping_add(work(i ^ s)); }
            let with = t.elapsed().as_nanos() as f64 / n as f64;
            eprintln!("work {base:.1} ns -> {with:.1} ns with a zone (+{:.2} ns/zone)", with - base);
            best = best.min(with - base);
        }
        std::hint::black_box(s);
        eprintln!("zone cost: tight loop {tight:.2} ns/zone (begin+end), incremental {best:.2} ns/zone");
        flush();
        // coarse clock: shared ticker word instead of rdtsc
        let period = use_coarse_clock(1000);
        let t = std::time::Instant::now();
        for _ in 0..n_tight { let _z = crate::zone!("empty-coarse"); }
        let tight_c = t.elapsed().as_nanos() as f64 / n_tight as f64;
        flush();
        let long = { let _z = crate::zone!("coarse-20us"); let t = std::time::Instant::now(); while t.elapsed().as_micros() < 20 {} };
        let _ = long;
        use_exact_clock();
        std::hint::black_box(s);
        eprintln!("coarse clock ({period} ticks/update): tight loop {tight_c:.2} ns/zone");
        flush();
        stop();
        let z = read(&path).unwrap();
        let cal = z.calibration();
        let zs = z.zones(&cal);
        let outer = zs.iter().find(|x| x.name == "outer").unwrap();
        let inner: Vec<_> = zs.iter().filter(|x| x.name == "inner").collect();
        assert_eq!(inner.len(), 3);
        assert!(inner.iter().all(|i| i.depth == 1 && i.start_ns >= outer.start_ns && i.end_ns <= outer.end_ns && i.thread == outer.thread));
        let ot = zs.iter().find(|x| x.name == "other-thread").unwrap();
        assert_ne!(ot.thread, outer.thread);
        assert!(ot.end_ns - ot.start_ns >= 1_500_000, "{:?}", ot);
        assert!(outer.file.ends_with("zone.rs") && outer.line > 0);
        let tight_n = zs.iter().filter(|x| x.name == "empty").count() as u64;
        let work_n = zs.iter().filter(|x| x.name == "work").count() as u64;
        eprintln!("recorded {} zones (empty {tight_n}, work {work_n}), dropped {} events, calibration {} pairs resid {:.0} ns", zs.len(), z.dropped, z.cal.len(), cal.resid_ns);
        assert_eq!(tight_n, n_tight);
        assert!(work_n * 2 + z.dropped + 64 >= 3 * 2 * n, "every zone recorded or counted as dropped");
        // Target: < 10 ns/zone. Exact mode reads rdtsc twice per zone; on Zen 5 one rdtsc costs
        // 6.7 ns, so exact zones cannot reach 10 ns here (measured 13-18 ns back to back, bounded
        // to catch regressions). The coarse clock meets the target at ~1 us resolution.
        assert!(tight < 30.0, "tight-loop zone cost {tight:.2} ns");
        // (the incremental cost next to real work is mostly hidden by out-of-order execution;
        // the back-to-back tight loop is the honest per-zone cost)
        assert!(best < 16.0, "incremental zone cost {best:.2} ns");
        assert!(tight_c < 10.0, "coarse-clock zone cost {tight_c:.2} ns (target < 10 ns)");
        let c20 = zs.iter().find(|x| x.name == "coarse-20us").unwrap();
        let d = (c20.end_ns - c20.start_ns) as f64;
        assert!((18_000.0..23_000.0).contains(&d), "coarse 20 us zone measured {d} ns");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
