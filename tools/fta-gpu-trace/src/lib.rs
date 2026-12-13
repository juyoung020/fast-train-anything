pub mod convert;
pub mod engine;
pub mod format;
pub mod hooks;
pub mod idle;

use fta_prof_model::Session;
use std::path::PathBuf;

pub use idle::{idle_findings, idle_gaps, HostCause, IdleGap};

#[derive(Debug, Clone)]
pub struct Cfg {
        pub trace_file: Option<PathBuf>,
    pub control_file: Option<PathBuf>,
        pub dormant: bool,
        pub duration_s: Option<f64>,
    pub kernels: bool,
    pub memory: bool,
    pub sync: bool,
    pub runtime_api: bool,
    pub driver_api: bool,
    pub nvtx: bool,
    pub overhead: bool,
        pub flush_ms: u32,
    pub buffer_bytes: usize,
        pub hw_trace: bool,
        pub min_gap_ns: u64,
}

impl Default for Cfg {
    fn default() -> Self {
        Cfg { trace_file: None, control_file: None, dormant: false, duration_s: None, kernels: true, memory: true, sync: true, runtime_api: true,
            driver_api: false, nvtx: true, overhead: true, flush_ms: 500, buffer_bytes: 8 << 20, hw_trace: false, min_gap_ns: 10_000 }
    }
}

impl Cfg {
        pub fn from_env() -> Cfg {
        let mut c = Cfg::default();
        let v = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty());
        c.trace_file = v("FTA_TRACE_OUT").map(PathBuf::from);
        c.control_file = v("FTA_TRACE_CTL").map(PathBuf::from);
        c.dormant = v("FTA_TRACE_MODE").as_deref() == Some("dormant");
        c.duration_s = v("FTA_TRACE_SECONDS").and_then(|s| s.parse().ok());
        if let Some(s) = v("FTA_TRACE_DRIVER") { c.driver_api = s == "1"; }
        if let Some(k) = v("FTA_TRACE_KINDS") {
            let has = |x: &str| k.split(',').any(|y| y.trim() == x);
            c.kernels = has("kernel"); c.memory = has("memory"); c.sync = has("sync"); c.runtime_api = has("runtime");
            c.driver_api = has("driver"); c.nvtx = has("nvtx"); c.overhead = has("overhead");
        }
        if let Some(s) = v("FTA_TRACE_HW") { c.hw_trace = s == "1"; }
        if let Some(s) = v("FTA_TRACE_FLUSH_MS") { c.flush_ms = s.parse().unwrap_or(c.flush_ms); }
        if let Some(s) = v("FTA_TRACE_BUF_MB") { c.buffer_bytes = s.parse::<usize>().unwrap_or(8) << 20; }
        c
    }
}

#[derive(Debug)]
pub struct Error(pub String);
impl std::fmt::Display for Error { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) } }
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

pub fn collect(cfg: &Cfg, sink: &mut Session) -> Result<()> {
    let p = cfg.trace_file.as_ref().ok_or_else(|| Error("Cfg.trace_file not set".into()))?;
    let d = format::read_file(p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
    convert::into_session(&d, sink);
    Ok(())
}

pub fn to_session(d: &format::Decoded, cfg: &Cfg, sink: &mut Session) {
    convert::into_session(d, sink);
    let gaps = idle_gaps(sink, cfg.min_gap_ns);
    let f = idle_findings(sink, &gaps);
    sink.findings.extend(f);
}

pub struct InProcess { _p: () }
impl InProcess {
    pub fn start(cfg: &Cfg) -> Result<InProcess> {
        let e = engine::init(cfg, engine::Out::Mem(Vec::new())).map_err(Error)?;
        e.enable().map_err(Error)?;
        Ok(InProcess { _p: () })
    }
    pub fn stop(self, sink: &mut Session) -> Result<format::Stats> {
        let e = engine::engine().ok_or_else(|| Error("not started".into()))?;
        e.disable();
        let bytes = e.take_mem();
        let mut d = format::Decoder::new();
        d.push(&bytes).map_err(|x| Error(x.to_string()))?;
        convert::into_session(&d.out, sink);
        Ok(e.stats())
    }
}

pub mod control {
        use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);

        pub fn send(ctl: &Path, cmd: &str) -> std::io::Result<()> {
        let seq = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0) + SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = ctl.with_extension("tmp");
        std::fs::write(&tmp, format!("{seq} {cmd}\n"))?;
        std::fs::rename(&tmp, ctl)
    }

    #[derive(Debug, Clone, PartialEq)]
    pub enum Cmd { On(Option<f64>), Off, Flush, MemSnap, Exit }

    pub fn parse(s: &str) -> Option<(u64, Cmd)> {
        let mut it = s.split_whitespace();
        let seq = it.next()?.parse().ok()?;
        let cmd = match it.next()? { "on" => Cmd::On(it.next().and_then(|x| x.parse().ok())), "off" => Cmd::Off, "flush" => Cmd::Flush, "memsnap" => Cmd::MemSnap, "exit" => Cmd::Exit, _ => return None };
        Some((seq, cmd))
    }
}

fn spawn_controller(cfg: Cfg) {
    let _ = std::thread::Builder::new().name("fta-trace-ctl".into()).spawn(move || {
        let e = match engine::engine() { Some(e) => e, None => return };
        let mut last_seq = 0u64;
        let mut deadline = if e.active.load(std::sync::atomic::Ordering::Relaxed) { cfg.duration_s.map(|s| std::time::Instant::now() + std::time::Duration::from_secs_f64(s)) } else { None };
        if let Some(p) = &cfg.control_file { if let Ok(s) = std::fs::read_to_string(p) { if let Some((q, _)) = control::parse(&s) { last_seq = q; } } }
        let period = std::time::Duration::from_millis(cfg.flush_ms.max(50) as u64);
        let mut last_flush = std::time::Instant::now();
        loop {
            std::thread::sleep(std::time::Duration::from_millis(50));
            if let Some(d) = deadline { if std::time::Instant::now() >= d { e.disable(); deadline = None; } }
            if cfg.flush_ms > 0 && e.active.load(std::sync::atomic::Ordering::Relaxed) && last_flush.elapsed() >= period { hooks::calib(&e.cupti); e.flush(true); last_flush = std::time::Instant::now(); }
            else { e.drain_side(); }
            let Some(p) = &cfg.control_file else { continue };
            let Ok(s) = std::fs::read_to_string(p) else { continue };
            let Some((seq, cmd)) = control::parse(&s) else { continue };
            if seq == last_seq { continue; }
            last_seq = seq;
            match cmd {
                control::Cmd::On(secs) => { let _ = e.enable(); deadline = secs.or(cfg.duration_s).map(|s| std::time::Instant::now() + std::time::Duration::from_secs_f64(s)); }
                control::Cmd::Off => { e.disable(); deadline = None; }
                control::Cmd::Flush => e.flush(false),
                control::Cmd::MemSnap => { hooks::snapshot(&e.cupti, hooks::SNAP_REQUEST); e.drain_side(); }
                control::Cmd::Exit => { e.flush(false); std::process::exit(0); }
            }
        }
    });
}

extern "C" fn at_exit() {
    if let Some(e) = engine::engine() { e.exit_flush(); }
}
extern "C" { fn atexit(cb: extern "C" fn()) -> std::os::raw::c_int; }

#[no_mangle]
pub extern "C" fn InitializeInjection() -> std::os::raw::c_int {
    let cfg = Cfg::from_env();
    let path = cfg.trace_file.clone().unwrap_or_else(|| PathBuf::from(format!("fta-trace-{}.bin", std::process::id())));
    let f = match std::fs::File::create(&path) { Ok(f) => f, Err(e) => { eprintln!("fta-gpu-trace: cannot create {}: {e}", path.display()); return 0; } };
    let e = match engine::init(&cfg, engine::Out::File(std::io::BufWriter::with_capacity(1 << 20, f))) { Ok(e) => e, Err(x) => { eprintln!("fta-gpu-trace: {x}"); return 0; } };
    if std::env::var_os("NVTX_INJECTION64_PATH").is_none() { std::env::set_var("NVTX_INJECTION64_PATH", e.cupti.path()); }
    if !cfg.dormant { if let Err(x) = e.enable() { eprintln!("fta-gpu-trace: {x}"); } }
    unsafe { atexit(at_exit) };
    spawn_controller(cfg);
    chain_injection();
    1
}

fn chain_injection() {
    let Some(lib) = std::env::var_os("FTA_CHAIN_INJECTION").filter(|s| !s.is_empty()) else { return };
    type Init = unsafe extern "C" fn() -> std::os::raw::c_int;
    #[cfg(windows)]
    let f: Option<Init> = unsafe {
        use std::os::windows::ffi::OsStrExt;
        extern "system" {
            fn LoadLibraryW(n: *const u16) -> *mut std::ffi::c_void;
            fn GetProcAddress(h: *mut std::ffi::c_void, n: *const std::ffi::c_char) -> *mut std::ffi::c_void;
        }
        let w: Vec<u16> = lib.encode_wide().chain(Some(0)).collect();
        let h = LoadLibraryW(w.as_ptr());
        let p = if h.is_null() { std::ptr::null_mut() } else { GetProcAddress(h, c"InitializeInjection".as_ptr()) };
        (!p.is_null()).then(|| std::mem::transmute::<*mut std::ffi::c_void, Init>(p))
    };
    #[cfg(unix)]
    let f: Option<Init> = unsafe {
        use std::os::unix::ffi::OsStrExt;
        extern "C" {
            fn dlopen(n: *const std::ffi::c_char, flags: i32) -> *mut std::ffi::c_void;
            fn dlsym(h: *mut std::ffi::c_void, n: *const std::ffi::c_char) -> *mut std::ffi::c_void;
        }
        let c = std::ffi::CString::new(lib.as_bytes()).unwrap_or_default();
        let h = dlopen(c.as_ptr(), 2 );
        let p = if h.is_null() { std::ptr::null_mut() } else { dlsym(h, c"InitializeInjection".as_ptr()) };
        (!p.is_null()).then(|| std::mem::transmute::<*mut std::ffi::c_void, Init>(p))
    };
    match f {
        Some(f) => { unsafe { f() }; }
        None => eprintln!("fta-gpu-trace: FTA_CHAIN_INJECTION {}: cannot load InitializeInjection", lib.to_string_lossy()),
    }
}
