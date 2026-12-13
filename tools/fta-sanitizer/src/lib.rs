use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

mod nvrtc;

type P = *mut c_void;
type SanResult = c_int;

const DOM_DRIVER: u32 = 1;
const DOM_RESOURCE: u32 = 3;
const DOM_SYNC: u32 = 4;
const DOM_LAUNCH: u32 = 5;
const DOM_MEMCPY: u32 = 6;
const DOM_MEMSET: u32 = 7;
const CB_CTX_CREATED: u32 = 3;
const CB_CTX_DESTROY_STARTING: u32 = 4;
const CB_MODULE_LOADED: u32 = 9;
const CB_MODULE_UNLOAD: u32 = 10;
const CB_DEV_ALLOC: u32 = 11;
const CB_DEV_FREE: u32 = 12;
const CB_HOST_ALLOC: u32 = 13;
const CB_HOST_FREE: u32 = 14;
const CB_ALLOC_ASYNC: u32 = 15;
const CB_FREE_ASYNC: u32 = 16;
const CB_VIRT_RESERVE: u32 = 26;
const CB_VIRT_RELEASE: u32 = 27;
const CB_LAUNCH_BEGIN: u32 = 1;
const CB_LAUNCH_END: u32 = 3;
const INSTR_BLOCK_EXIT: u32 = 2;
const CB_MEMCPY_STARTING: u32 = 1;
const CB_MEMSET_STARTING: u32 = 1;
const DRV_LAUNCH: u32 = 307;
const DRV_LAUNCH_PTSZ: u32 = 442;
const DRV_LAUNCH_EX: u32 = 652;
const DRV_LAUNCH_EX_PTSZ: u32 = 653;
const INSTR_GLOBAL: u32 = 3;
const INSTR_SHARED: u32 = 4;
const INSTR_BARRIER: u32 = 6;
const INSTR_SYNCWARP: u32 = 7;
const MEM_FLAG_MODULE: u32 = 0x1;
const MEM_FLAG_MANAGED: u32 = 0x2;
const MEM_FLAG_HOST_MAPPED: u32 = 0x4;
const MEM_FLAG_HOST_PINNED: u32 = 0x8;
const DIR_H2D: u32 = 2;
const DIR_D2D: u32 = 4;

#[repr(C)]
struct CallbackData { site: c_int, function_name: *const c_char, params: *const c_void, ret: *const c_void, symbol: *const c_char, ctx: P }
#[repr(C)]
struct ContextData { ctx: P, green: P, device: c_int }
#[repr(C)]
struct ModuleData { ctx: P, module: P, cubin_size: usize, cubin: *const u8, library: P }
#[repr(C)]
struct MemoryData { address: u64, size: u64, ctx: P, device: c_int, stream: P, h_stream: P, pool: P, flags: u32, permissions: u32, visibility: c_int, source_device: c_int }
#[repr(C)]
struct VirtualRange { address: u64, size: u64 }
#[repr(C)]
struct SyncData { ctx: P, stream: P, h_stream: P, green: P }
#[repr(C)]
struct LaunchData {
    ctx: P, stream: P, h_stream: P, module: P, function: P, function_name: *const c_char,
    grid: [u32; 3], block: [u32; 3], cluster: [u32; 3], grid_id: u64, h_launch: P, device: c_int,
    api_ctx: P, api_stream: P, h_api_stream: P, split_part: u32,
}
#[repr(C)]
struct MemcpyData {
    src_ctx: P, dst_ctx: P, src_stream: P, h_src_stream: P, dst_stream: P, h_dst_stream: P,
    src: u64, dst: u64, size: u64, width: u64, height: u64, depth: u64, src_pitch: u64, dst_pitch: u64,
    is_async: u32, direction: u32, api_ctx: P, api_stream: P, h_api_stream: P,
}
#[repr(C)]
struct MemsetData { ctx: P, stream: P, h_stream: P, address: u64, width: u64, height: u64, pitch: u64, element_size: u32, value: u32, is_async: u32 }

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DevAlloc { start: u64, end: u64, shadow: u64, rshadow: u64 }
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DevErr { kind: u32, flags: u32, pc: u64, addr: u64, size: u32, other: u32, b: [u32; 3], t: [u32; 3], valid: u32, pad: u32 }
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Seen { key: u64, count: u32, idx: u32 }
#[repr(C)]
#[derive(Clone, Copy)]
struct View {
    allocs: u64, n_allocs: u32, mode: u32,
    errs: u64, err_count: u64, max_errs: u32, race_slots: u32,
    seen: u64, seen_mask: u32, race_words: u32,
    race_shadow: u64, race_epoch: u64, race_owner: u64, launch_seq: u32, pad: u32,
    sync: u64, sync_slots: u32, pad2: u32, wr: u64,
}

pub const KIND_NAMES: [&str; 13] = ["?", "oob-global", "oob-shared", "uninit-read", "race-raw", "race-war", "race-waw", "misaligned", "sync-divergent", "sync-missed", "race-global-raw", "race-global-war", "race-global-waw"];
const M_MEM: u32 = 1;
const M_INIT: u32 = 2;
const M_RACE: u32 = 4;
const M_SYNC: u32 = 8;
const M_NAN: u32 = 16;
const SYNC_BYTES: u64 = 4192;
const SYNC_SLOTS: u32 = 4096;
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Wr { nlo: u64, hi: u64, sizes: u32, pad: u32 }


type CbFn = unsafe extern "system" fn(P, u32, u32, *const c_void);
#[allow(non_snake_case)]
struct Api {
    _lib: libloading::Library,
    _cuda: Option<libloading::Library>,
    subscribe: unsafe extern "system" fn(*mut P, CbFn, P) -> SanResult,
    enable_domain: unsafe extern "system" fn(u32, P, u32) -> SanResult,
    enable_callback: unsafe extern "system" fn(u32, P, u32, u32) -> SanResult,
    add_patches: unsafe extern "system" fn(*const c_void, P) -> SanResult,
    patch_instructions: unsafe extern "system" fn(u32, P, *const c_char) -> SanResult,
    patch_module: unsafe extern "system" fn(P) -> SanResult,
    set_launch_data: unsafe extern "system" fn(P, P, P, *const c_void) -> SanResult,
    func_pc: unsafe extern "system" fn(P, *const c_char, *mut u64, *mut u64) -> SanResult,
    alloc: unsafe extern "system" fn(P, *mut P, usize) -> SanResult,
    alloc_host: unsafe extern "system" fn(P, *mut P, usize) -> SanResult,
    free: unsafe extern "system" fn(P, P) -> SanResult,
    h2d: unsafe extern "system" fn(P, P, usize, P) -> SanResult,
    d2h: unsafe extern "system" fn(P, P, usize, P) -> SanResult,
    memset: unsafe extern "system" fn(P, c_int, usize, P) -> SanResult,
    dev_attr: Option<unsafe extern "system" fn(*mut c_int, c_int, c_int) -> c_int>,
}

fn sanitizer_dll() -> Vec<PathBuf> {
    let mut v = vec![];
    if let Ok(p) = std::env::var("FTA_SAN_DLL") { v.push(PathBuf::from(p)); }
    let name = if cfg!(windows) { "sanitizer-public.dll" } else { "libsanitizer-public.so" };
    for k in ["CUDA_PATH", "CUDA_HOME"] {
        if let Ok(c) = std::env::var(k) { v.push(PathBuf::from(c).join("compute-sanitizer").join(name)); }
    }
    if !cfg!(windows) { v.push(PathBuf::from("/usr/local/cuda/compute-sanitizer").join(name)); }
    v.push(PathBuf::from(name));
    v
}

impl Api {
    fn load() -> Result<Api, String> {
        let mut last = String::from("not found");
        for p in sanitizer_dll() {
            match unsafe { libloading::Library::new(&p) } {
                Ok(lib) => return unsafe { Self::bind(lib) }.map_err(|e| format!("{}: {e}", p.display())),
                Err(e) => last = format!("{}: {e}", p.display()),
            }
        }
        Err(format!("cannot load the Compute Sanitizer API library ({last})"))
    }
    unsafe fn bind(lib: libloading::Library) -> Result<Api, libloading::Error> {
        macro_rules! f { ($n:literal) => { *lib.get(concat!($n, "\0").as_bytes())? } }
        let cuda = libloading::Library::new(if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" }).ok();
        let dev_attr = cuda.as_ref().and_then(|c| c.get(b"cuDeviceGetAttribute\0").ok().map(|s| *s));
        Ok(Api {
            subscribe: f!("sanitizerSubscribe"),
            enable_domain: f!("sanitizerEnableDomain"),
            enable_callback: f!("sanitizerEnableCallback"),
            add_patches: f!("sanitizerAddPatches"),
            patch_instructions: f!("sanitizerPatchInstructions"),
            patch_module: f!("sanitizerPatchModule"),
            set_launch_data: f!("sanitizerSetLaunchCallbackData"),
            func_pc: f!("sanitizerGetFunctionPcAndSize"),
            alloc: f!("sanitizerAlloc"),
            alloc_host: f!("sanitizerAllocHost"),
            free: f!("sanitizerFree"),
            h2d: f!("sanitizerMemcpyHostToDeviceAsync"),
            d2h: f!("sanitizerMemcpyDeviceToHost"),
            memset: f!("sanitizerMemset"),
            dev_attr,
            _cuda: cuda,
            _lib: lib,
        })
    }
}

struct Cfg {
    mode: u32,
    out: PathBuf,
    kernel: Option<regex::Regex>,
    max_launches: u64,
    budget_s: f64,
    max_errors: u32,
    init_budget: u64,
    race_budget: u64,
    grace_budget: u64,
    nan_dtype: Option<Dtype>,
    nan_all: bool,
    nan_budget: u64,
    arch: Option<String>,
    cache: PathBuf,
}

impl Cfg {
    fn from_env() -> Result<Cfg, String> {
        let g = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty());
        let num = |k: &str, d: f64| g(k).and_then(|s| s.parse::<f64>().ok()).unwrap_or(d);
        let mut mode = 0;
        for t in g("FTA_SAN_TOOL").unwrap_or_else(|| "memcheck".into()).split(',') {
            mode |= match t.trim() { "memcheck" => M_MEM, "initcheck" => M_INIT, "racecheck" => M_RACE, "synccheck" => M_SYNC, "nan" => M_NAN, "all" => M_MEM | M_INIT | M_RACE | M_SYNC, x => return Err(format!("unknown tool {x}")) };
        }
        let kernel = match g("FTA_SAN_KERNEL") { Some(r) => Some(regex::Regex::new(&r).map_err(|e| e.to_string())?), None => None };
        let cache = g("FTA_SAN_CACHE").map(PathBuf::from).unwrap_or_else(|| {
            let base = std::env::var_os("LOCALAPPDATA").or_else(|| std::env::var_os("XDG_CACHE_HOME")).map(PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir());
            base.join("fta-prof").join("sanitizer")
        });
        Ok(Cfg {
            mode,
            out: g("FTA_SAN_OUT").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(format!("fta-sanitizer-{}.json", std::process::id()))),
            kernel,
            max_launches: num("FTA_SAN_MAX_LAUNCHES", 0.0) as u64,
            budget_s: num("FTA_SAN_BUDGET_S", 0.0),
            max_errors: num("FTA_SAN_MAX_ERRORS", 4096.0).clamp(16.0, 1e6) as u32,
            init_budget: (num("FTA_SAN_INIT_MB", 4096.0) * 1048576.0) as u64,
            race_budget: (num("FTA_SAN_RACE_MB", 512.0) * 1048576.0) as u64,
            grace_budget: (num("FTA_SAN_GRACE_MB", 2048.0) * 1048576.0) as u64,
            nan_dtype: match g("FTA_SAN_NAN_DTYPE").as_deref() { None | Some("auto") => None, Some(d) => Some(Dtype::parse(d).ok_or(format!("unknown dtype {d}"))?) },
            nan_all: g("FTA_SAN_NAN_SCAN").as_deref() == Some("all"),
            nan_budget: (num("FTA_SAN_NAN_MB", 1024.0) * 1048576.0) as u64,
            arch: g("FTA_SAN_ARCH"),
            cache,
        })
    }
}

#[derive(Clone)]
struct AllocInfo { end: u64, shadow: u64, rshadow: u64, flags: u32, ctx: usize, kind: &'static str }

struct Ctx {
    view_ring: u64,
    errs_host: *mut DevErr,
    err_count: u64,
    seen: u64,
    seen_mask: u32,
    race_shadow: u64, race_epoch: u64, race_owner: u64, race_slots_max: u32, race_bytes: u64,
    table: u64, table_n: u32, table_cap: u32, table_ver: u64,
    sync: u64, wr: u64, wr_cap: u32,
}
const RING: u64 = 4096;
const SEEN: u32 = 1 << 14;

struct FuncInfo { name: String, module: usize, pc: u64, size: u64 }

#[derive(Default)]
struct Stats { checked: u64, skipped: u64, by_kernel: BTreeMap<String, u64>, init_untracked_bytes: u64, init_shadow_bytes: u64, grace_shadow_bytes: u64, grace_untracked_bytes: u64, sync_unchecked_blocks: u64, nan_scanned_launches: u64, nan_scanned_bytes: u64, nan_skipped_bytes: u64, race_capped_launches: u64, patched_modules: u64, patch_failures: Vec<String> }

struct State {
    api: Api,
    cfg: Cfg,
    sub: P,
    patch_image: Option<Vec<u8>>,
    ctxs: HashMap<usize, Ctx>,
    allocs: BTreeMap<u64, AllocInfo>,
    alloc_ver: u64,
    retired: Vec<(usize, u64)>,
    modules: HashMap<usize, (usize, Vec<u8>)>,
    module_count: usize,
    funcs: HashMap<usize, FuncInfo>,
    launches: HashMap<String, u64>,
    launch_seq: u32,
    first_check: Option<Instant>,
    budget_hit: bool,
    stats: Stats,
    errors: Vec<String>,
    t0: Instant,
    unreported: bool,
    pending: Option<Pending>,
    nan: Option<Value>,
}

struct Pending { ctx: usize, stream: P, kernel: String, nth: u64, seq: u64, table: Vec<(u64, u64, &'static str)> }
unsafe impl Send for State {}

static STATE: OnceLock<Mutex<State>> = OnceLock::new();
thread_local! { static LAST_SMEM: std::cell::Cell<(usize, u32)> = const { std::cell::Cell::new((0, 0)) }; }

fn st() -> Option<std::sync::MutexGuard<'static, State>> { STATE.get().map(|m| m.lock().unwrap_or_else(|e| e.into_inner())) }

impl State {
    fn ok(&mut self, r: SanResult, what: &str) -> bool {
        if r != 0 { self.errors.push(format!("{what}: SanitizerResult {r}")); }
        r == 0
    }
    unsafe fn dalloc(&mut self, ctx: P, n: usize) -> u64 {
        let mut p: P = std::ptr::null_mut();
        let r = (self.api.alloc)(ctx, &mut p, n.max(8));
        if self.ok(r, "sanitizerAlloc") { p as u64 } else { 0 }
    }
    unsafe fn dset(&mut self, p: u64, v: c_int, n: usize, stream: P) { let r = (self.api.memset)(p as P, v, n, stream); self.ok(r, "sanitizerMemset"); }
    unsafe fn h2d<T>(&mut self, dst: u64, src: &[T], stream: P) {
        let n = std::mem::size_of_val(src);
        if n == 0 { return; }
        let r = (self.api.h2d)(dst as P, src.as_ptr() as P, n, stream);
        self.ok(r, "sanitizerMemcpyHostToDeviceAsync");
    }

    unsafe fn context_created(&mut self, ctx: P, device: c_int) {
        if self.patch_image.is_none() {
            let arch = self.cfg.arch.clone().or_else(|| {
                let f = self.api.dev_attr?;
                let (mut ma, mut mi) = (0, 0);
                if f(&mut ma, 75, device) != 0 || f(&mut mi, 76, device) != 0 { return None; }
                Some(format!("sm_{ma}{mi}"))
            }).unwrap_or_else(|| "sm_120".into());
            match nvrtc::patch_cubin(include_str!("patch.cu"), &arch, &self.cfg.cache) {
                Ok(b) => self.patch_image = Some(b),
                Err(e) => { self.errors.push(format!("patch compile ({arch}): {e}")); return; }
            }
        }
        let img = self.patch_image.as_ref().unwrap().as_ptr();
        let r = (self.api.add_patches)(img as *const c_void, ctx);
        if !self.ok(r, "sanitizerAddPatches") { return; }
        let max_errs = self.cfg.max_errors as usize;
        let mut eh: P = std::ptr::null_mut();
        let r = (self.api.alloc_host)(ctx, &mut eh, max_errs * std::mem::size_of::<DevErr>());
        if !self.ok(r, "sanitizerAllocHost") { return; }
        std::ptr::write_bytes(eh as *mut u8, 0, max_errs * std::mem::size_of::<DevErr>());
        let view_ring = self.dalloc(ctx, RING as usize * std::mem::size_of::<View>());
        let err_count = self.dalloc(ctx, 8);
        let seen = self.dalloc(ctx, SEEN as usize * std::mem::size_of::<Seen>());
        let null = std::ptr::null_mut();
        self.dset(err_count, 0, 8, null);
        self.dset(seen, 0, SEEN as usize * std::mem::size_of::<Seen>(), null);
        let (mut race_shadow, mut race_epoch, mut race_owner, mut race_slots_max, mut race_bytes) = (0, 0, 0, 0, 0);
        if self.cfg.mode & 4 != 0 {
            race_bytes = self.cfg.race_budget.max(1 << 20);
            race_slots_max = 8192;
            race_shadow = self.dalloc(ctx, race_bytes as usize);
            race_epoch = self.dalloc(ctx, race_slots_max as usize * 1024 * 8);
            race_owner = self.dalloc(ctx, race_slots_max as usize * 8);
            self.dset(race_shadow, 0, race_bytes as usize, null);
            self.dset(race_epoch, 0, race_slots_max as usize * 1024 * 8, null);
            self.dset(race_owner, 0, race_slots_max as usize * 8, null);
        }
        self.ctxs.insert(ctx as usize, Ctx { view_ring, errs_host: eh as *mut DevErr, err_count, seen, seen_mask: SEEN - 1, race_shadow, race_epoch, race_owner, race_slots_max, race_bytes, table: 0, table_n: 0, table_cap: 0, table_ver: u64::MAX, sync: 0, wr: 0, wr_cap: 0 });
    }

    unsafe fn module_loaded(&mut self, d: &ModuleData) {
        if !self.ctxs.contains_key(&(d.ctx as usize)) { return; }
        let mut ok = true;
        let mut patch = |s: &mut State, id: u32, name: &str| {
            let n = CString::new(name).unwrap();
            let r = (s.api.patch_instructions)(id, d.module, n.as_ptr());
            if r != 0 { ok = false; s.stats.patch_failures.push(format!("{name}: {r}")); }
        };
        let m = self.cfg.mode;
        if m & (M_MEM | M_INIT | M_RACE | M_NAN) != 0 { patch(self, INSTR_GLOBAL, "fta_global"); }
        if m & M_RACE != 0 { patch(self, INSTR_SHARED, "fta_shared"); patch(self, INSTR_SYNCWARP, "fta_syncwarp"); }
        if m & (M_RACE | M_SYNC) != 0 { patch(self, INSTR_BARRIER, "fta_barrier"); }
        if m & M_SYNC != 0 { patch(self, INSTR_BLOCK_EXIT, "fta_block_exit"); }
        let r = (self.api.patch_module)(d.module);
        if r != 0 { ok = false; self.stats.patch_failures.push(format!("sanitizerPatchModule: {r}")); }
        if ok { self.stats.patched_modules += 1; }
        let idx = self.module_count;
        self.module_count += 1;
        let bytes = if d.cubin.is_null() || d.cubin_size == 0 || d.cubin_size > 512 << 20 { vec![] } else { std::slice::from_raw_parts(d.cubin, d.cubin_size).to_vec() };
        self.modules.insert(d.module as usize, (idx, bytes));
    }

    fn mem_alloc(&mut self, d: &MemoryData, host: bool) {
        if d.size == 0 { return; }
        let mut shadow = 0u64;
        let tracked_init = !host && d.flags & (MEM_FLAG_MANAGED | MEM_FLAG_HOST_MAPPED | MEM_FLAG_HOST_PINNED) == 0;
        if self.cfg.mode & 2 != 0 && tracked_init {
            if self.stats.init_shadow_bytes + d.size <= self.cfg.init_budget && self.ctxs.contains_key(&(d.ctx as usize)) {
                unsafe {
                    shadow = self.dalloc(d.ctx, d.size as usize);
                    let v = if d.flags & MEM_FLAG_MODULE != 0 { 1 } else { 0 };
                    if shadow != 0 { self.dset(shadow, v, d.size as usize, d.h_stream); self.stats.init_shadow_bytes += d.size; }
                }
            } else { self.stats.init_untracked_bytes += d.size; }
        }
        let mut rshadow = 0u64;
        if self.cfg.mode & M_RACE != 0 && !host && d.flags & (MEM_FLAG_HOST_MAPPED | MEM_FLAG_HOST_PINNED) == 0 {
            let n = d.size.div_ceil(4) * 8;
            if self.stats.grace_shadow_bytes + n <= self.cfg.grace_budget && self.ctxs.contains_key(&(d.ctx as usize)) {
                unsafe {
                    rshadow = self.dalloc(d.ctx, n as usize);
                    if rshadow != 0 { self.dset(rshadow, 0, n as usize, d.h_stream); self.stats.grace_shadow_bytes += n; }
                }
            } else { self.stats.grace_untracked_bytes += d.size; }
        }
        let kind = if host { "host" } else if d.flags & MEM_FLAG_MODULE != 0 { "module" } else if d.flags & MEM_FLAG_MANAGED != 0 { "managed" } else { "device" };
        self.allocs.insert(d.address, AllocInfo { end: d.address + d.size, shadow, rshadow, flags: d.flags, ctx: d.ctx as usize, kind });
        self.alloc_ver += 1;
    }
    fn mem_free(&mut self, addr: u64) {
        if let Some(a) = self.allocs.remove(&addr) {
            if a.shadow != 0 { self.retired.push((a.ctx, a.shadow)); self.stats.init_shadow_bytes -= a.end - addr; }
            if a.rshadow != 0 { self.retired.push((a.ctx, a.rshadow)); self.stats.grace_shadow_bytes -= (a.end - addr).div_ceil(4) * 8; }
            self.alloc_ver += 1;
        }
    }
        unsafe fn mark_init(&mut self, addr: u64, len: u64, stream: P) {
        if self.cfg.mode & 2 == 0 || len == 0 { return; }
        let Some((&start, a)) = self.allocs.range(..=addr).next_back() else { return };
        if a.shadow == 0 || addr >= a.end { return; }
        let (sh, n) = (a.shadow + (addr - start), len.min(a.end - addr));
        self.dset(sh, 1, n as usize, stream);
    }

    unsafe fn launch(&mut self, d: &LaunchData) {
        self.pending = None;
        let name = if d.function_name.is_null() { String::from("?") } else { CStr::from_ptr(d.function_name).to_string_lossy().into_owned() };
        let null = std::ptr::null_mut();
        let ctx_key = d.ctx as usize;
        let mut check = self.ctxs.contains_key(&ctx_key) && self.patch_image.is_some() && !self.budget_hit;
        if check { if let Some(re) = &self.cfg.kernel { check = re.is_match(&name); } }
        let n = self.launches.entry(name.clone()).or_default();
        if check && self.cfg.max_launches > 0 && *n >= self.cfg.max_launches { check = false; }
        if check && self.cfg.budget_s > 0.0 {
            let t = *self.first_check.get_or_insert_with(Instant::now);
            if t.elapsed().as_secs_f64() > self.cfg.budget_s { self.budget_hit = true; check = false; }
        }
        if !check {
            self.stats.skipped += 1;
            (self.api.set_launch_data)(d.h_launch, d.function, d.h_stream, null);
            return;
        }
        *n += 1;
        self.unreported = true;
        self.stats.checked += 1;
        *self.stats.by_kernel.entry(name.clone()).or_default() += 1;
        if !self.funcs.contains_key(&(d.function as usize)) {
            let (mut pc, mut size) = (0u64, 0u64);
            let cn = CString::new(name.clone()).unwrap_or_default();
            if (self.api.func_pc)(d.module, cn.as_ptr(), &mut pc, &mut size) != 0 { pc = 0; }
            let module = self.modules.get(&(d.module as usize)).map(|m| m.0).unwrap_or(usize::MAX);
            self.funcs.insert(d.function as usize, FuncInfo { name: name.clone(), module, pc, size });
        }
        let ver = self.alloc_ver;
        if self.ctxs[&ctx_key].table_ver != ver {
            let rows: Vec<DevAlloc> = self.allocs.iter().map(|(s, a)| DevAlloc { start: *s, end: a.end, shadow: a.shadow, rshadow: a.rshadow }).collect();
            let need = rows.len().max(1) as u32;
            let (old, cap) = { let c = &self.ctxs[&ctx_key]; (c.table, c.table_cap) };
            let (buf, cap) = if old != 0 && cap >= need { (old, cap) } else {
                if old != 0 { self.retired.push((ctx_key, old)); }
                let cap = need.next_power_of_two().max(256);
                (self.dalloc(d.ctx, cap as usize * std::mem::size_of::<DevAlloc>()), cap)
            };
            let buf = if buf == old && old != 0 {
                self.retired.push((ctx_key, old));
                self.dalloc(d.ctx, cap as usize * std::mem::size_of::<DevAlloc>())
            } else { buf };
            self.h2d(buf, &rows, d.h_stream);
            let c = self.ctxs.get_mut(&ctx_key).unwrap();
            c.table = buf; c.table_n = rows.len() as u32; c.table_cap = cap; c.table_ver = ver;
        }
        let c = &self.ctxs[&ctx_key];
        let (mut race_slots, mut race_words) = (0u32, 0u32);
        if self.cfg.mode & 4 != 0 && c.race_shadow != 0 {
            let dynamic = LAST_SMEM.with(|l| { let (f, b) = l.get(); if f == d.function as usize { b } else { 0 } });
            let static_b = self.modules.get(&(d.module as usize)).map(|m| static_smem(&m.1, &name)).unwrap_or(48 << 10);
            race_words = ((static_b + dynamic as u64 + 3) / 4).max(1) as u32;
            let blocks = d.grid.iter().map(|&x| x.max(1) as u64).product::<u64>();
            let per_slot = race_words as u64 * 16;
            let fit = (c.race_bytes / per_slot).min(c.race_slots_max as u64);
            race_slots = blocks.min(fit) as u32;
            if (race_slots as u64) < blocks.min(4096) { self.stats.race_capped_launches += 1; }
        }
        self.launch_seq = self.launch_seq.wrapping_add(1);
        let blocks = d.grid.iter().map(|&x| x.max(1) as u64).product::<u64>();
        let (mut sync, mut sync_slots) = (0u64, 0u32);
        if self.cfg.mode & M_SYNC != 0 {
            if self.ctxs[&ctx_key].sync == 0 { let p = self.dalloc(d.ctx, (SYNC_SLOTS as u64 * SYNC_BYTES) as usize); self.ctxs.get_mut(&ctx_key).unwrap().sync = p; }
            sync = self.ctxs[&ctx_key].sync;
            if sync != 0 {
                sync_slots = blocks.min(SYNC_SLOTS as u64) as u32;
                self.stats.sync_unchecked_blocks += blocks - sync_slots as u64;
                self.dset(sync, 0, (sync_slots as u64 * SYNC_BYTES) as usize, d.h_stream);
            }
        }
        let mut wr = 0u64;
        if self.cfg.mode & M_NAN != 0 && self.nan.is_none() {
            let n = self.ctxs[&ctx_key].table_n.max(1);
            if self.ctxs[&ctx_key].wr_cap < n {
                let old = self.ctxs[&ctx_key].wr;
                if old != 0 { self.retired.push((ctx_key, old)); }
                let cap = n.next_power_of_two().max(256);
                let p = self.dalloc(d.ctx, cap as usize * std::mem::size_of::<Wr>());
                let c = self.ctxs.get_mut(&ctx_key).unwrap();
                c.wr = p; c.wr_cap = if p != 0 { cap } else { 0 };
            }
            wr = self.ctxs[&ctx_key].wr;
            if wr != 0 { self.dset(wr, 0, n as usize * std::mem::size_of::<Wr>(), d.h_stream); }
            let table = self.allocs.iter().map(|(s, a)| (*s, a.end, a.kind)).collect();
            self.pending = Some(Pending { ctx: ctx_key, stream: d.h_stream, kernel: name.clone(), nth: self.launches[&name], seq: self.stats.checked, table });
        }
        let c = &self.ctxs[&ctx_key];
        let v = View {
            allocs: c.table, n_allocs: c.table_n, mode: self.cfg.mode,
            errs: c.errs_host as u64, err_count: c.err_count, max_errs: self.cfg.max_errors, race_slots,
            seen: c.seen, seen_mask: c.seen_mask, race_words,
            race_shadow: c.race_shadow, race_epoch: c.race_epoch, race_owner: c.race_owner, launch_seq: self.launch_seq, pad: 0,
            sync, sync_slots, pad2: 0, wr,
        };
        let slot = c.view_ring + (self.launch_seq as u64 % RING) * std::mem::size_of::<View>() as u64;
        self.h2d(slot, std::slice::from_ref(&v), d.h_stream);
        let r = (self.api.set_launch_data)(d.h_launch, d.function, d.h_stream, slot as *const c_void);
        self.ok(r, "sanitizerSetLaunchCallbackData");
    }

    unsafe fn launch_end(&mut self) {
        let Some(p) = self.pending.take() else { return };
        let Some(c) = self.ctxs.get(&p.ctx) else { return };
        let n = p.table.len();
        let mut rows = vec![Wr::default(); n];
        let tracked = c.wr != 0 && self.stats.patched_modules > 0 && self.stats.patch_failures.is_empty() && !self.cfg.nan_all;
        if tracked && n > 0 && (self.api.d2h)(rows.as_mut_ptr() as P, c.wr as P, n * std::mem::size_of::<Wr>(), p.stream) != 0 { return; }
        let ranges: Vec<NanRange> = p.table.iter().zip(&rows).filter_map(|(&(start, end, kind), w)| {
            if tracked {
                if w.hi == 0 { return None; }
                let lo = (!w.nlo).max(start);
                Some(NanRange { start, end, kind, lo, hi: w.hi.min(end), dtype: self.cfg.nan_dtype.unwrap_or_else(|| Dtype::from_sizes(w.sizes)) })
            } else if kind == "device" || kind == "managed" {
                Some(NanRange { start, end, kind, lo: start, hi: end, dtype: self.cfg.nan_dtype.unwrap_or(Dtype::F32) })
            } else { None }
        }).collect();
        self.stats.nan_scanned_launches += 1;
        let mut budget = self.cfg.nan_budget;
        for r in &ranges {
            let mut lo = r.lo - (r.lo - r.start) % r.dtype.size();
            while lo < r.hi {
                let len = (r.hi - lo).min(64 << 20).min(budget);
                if len == 0 { self.stats.nan_skipped_bytes += r.hi - lo; break; }
                let mut buf = vec![0u8; len as usize];
                if (self.api.d2h)(buf.as_mut_ptr() as P, lo as P, len as usize, p.stream) != 0 { break; }
                budget -= len;
                self.stats.nan_scanned_bytes += len;
                if let Some(hit) = scan_nonfinite(&buf, r.dtype) {
                    let off = lo - r.start + hit.index as u64 * r.dtype.size();
                    let count = scan_count(&buf, r.dtype);
                    self.nan = Some(json!({
                        "kernel": p.kernel, "launch_of_kernel": p.nth, "checked_launch": p.seq, "value": hit.what, "bits": format!("{:#x}", hit.bits),
                        "dtype": r.dtype.name(), "index": off / r.dtype.size(), "byte_offset": off, "nonfinite_in_chunk": count,
                        "buffer": {"start": format!("{:#x}", r.start), "size": r.end - r.start, "kind": r.kind, "written_lo": format!("{:#x}", r.lo), "written_hi": format!("{:#x}", r.hi)},
                        "source": if tracked { "written-range" } else { "all-allocations" },
                    }));
                    self.write_report();
                    return;
                }
                lo += len;
            }
        }
    }

    unsafe fn synchronized(&mut self) {
        for (ctx, p) in std::mem::take(&mut self.retired) {
            let r = (self.api.free)(ctx as P, p as P);
            self.ok(r, "sanitizerFree");
        }
        self.write_report();
    }

        fn write_report(&mut self) { self.write_report_ex(true) }
        fn write_report_ex(&mut self, device: bool) {
        self.unreported = false;
        let mut errs: Vec<Value> = vec![];
        let (mut total, mut dropped) = (0u64, 0u64);
        let mut used_modules: BTreeMap<usize, ()> = BTreeMap::new();
        let ctxs: Vec<(usize, u64, u64, *mut DevErr)> = self.ctxs.iter().map(|(k, c)| (*k, c.err_count, c.seen, c.errs_host)).collect();
        for (_ctx, err_count, seen_p, errs_host) in ctxs {
            let mut cnt = [0u32; 2];
            let alive = device && unsafe { (self.api.d2h)(cnt.as_mut_ptr() as P, err_count as P, 8, std::ptr::null_mut()) } == 0;
            let mut seen = vec![Seen::default(); SEEN as usize];
            let have_seen = alive && unsafe { (self.api.d2h)(seen.as_mut_ptr() as P, seen_p as P, seen.len() * std::mem::size_of::<Seen>(), std::ptr::null_mut()) } == 0;
            let hits: HashMap<u32, u32> = if have_seen { seen.iter().filter(|s| s.key != 0).map(|s| (s.idx, s.count)).collect() } else { HashMap::new() };
            total += cnt[0] as u64;
            dropped += cnt[1] as u64;
            for i in 0..self.cfg.max_errors as usize {
                let e = unsafe { std::ptr::read_volatile(errs_host.add(i)) };
                if e.valid == 0 { if alive && i >= cnt[0] as usize { break; } continue; }
                let f = self.funcs.values().filter(|f| f.pc != 0 && e.pc >= f.pc && e.pc < f.pc + f.size.max(1)).min_by_key(|f| f.size);
                if let Some(f) = f { if f.module != usize::MAX { used_modules.insert(f.module, ()); } }
                let alloc = self.allocs.range(..=e.addr).next_back().map(|(s, a)| json!({"start": format!("{s:#x}"), "size": a.end - s, "kind": a.kind, "offset": e.addr as i128 - *s as i128}));
                let near_end = self.allocs.range(..=e.addr).next_back().map(|(s, a)| e.addr >= a.end && e.addr - a.end < 1 << 20 && e.addr >= *s).unwrap_or(false);
                let kind = KIND_NAMES.get(e.kind as usize).copied().unwrap_or("?");
                if kind.starts_with("sync") {
                    let other = f.filter(|f| e.addr >= f.pc && e.addr < f.pc + f.size.max(1)).map(|f| e.addr - f.pc);
                    errs.push(json!({
                        "kind": kind, "kernel": f.map(|f| f.name.clone()), "module": f.map(|f| f.module).filter(|m| *m != usize::MAX),
                        "pc": format!("{:#x}", e.pc), "func_offset": f.map(|f| e.pc - f.pc), "barrier_index": e.size,
                        "other_func_offset": other, "barriers_max": if kind == "sync-missed" { Some(e.other) } else { None },
                        "block": e.b, "thread": e.t, "count": hits.get(&(i as u32)).copied().unwrap_or(1),
                    }));
                    continue;
                }
                let global_race = kind.starts_with("race-global");
                errs.push(json!({
                    "kind": kind, "access": if e.flags & 4 != 0 { "atomic" } else if e.flags & 2 != 0 { "write" } else { "read" }, "size": e.size,
                    "kernel": f.map(|f| f.name.clone()), "module": f.map(|f| f.module).filter(|m| *m != usize::MAX),
                    "pc": format!("{:#x}", e.pc), "func_offset": f.map(|f| e.pc - f.pc),
                    "address": if (kind.starts_with("race") && !global_race) || kind == "oob-shared" { format!("smem+{:#x}", e.addr) } else { format!("{:#x}", e.addr) },
                    "block": e.b, "thread": e.t, "other_thread": if kind.starts_with("race") && !global_race { Some(e.other) } else { None },
                    "other_block": if global_race { Some(e.other) } else { None },
                    "shared_size": if kind == "oob-shared" { Some(e.other) } else { None },
                    "count": hits.get(&(i as u32)).copied().unwrap_or(1),
                    "alloc": if kind == "oob-global" && !near_end { None } else { alloc.filter(|_| (!kind.starts_with("race") || global_race) && kind != "oob-shared") },
                }));
            }
        }
        let dir = self.cfg.out.with_extension("modules");
        let mut mods = vec![];
        for (idx, bytes) in self.modules.values() {
            if used_modules.contains_key(idx) && !bytes.is_empty() {
                let _ = std::fs::create_dir_all(&dir);
                let p = dir.join(format!("module_{idx}.cubin"));
                if !p.exists() { let _ = std::fs::write(&p, bytes); }
                mods.push(json!({"module": idx, "cubin": p.display().to_string()}));
            }
        }
        let tool: Vec<&str> = [(M_MEM, "memcheck"), (M_INIT, "initcheck"), (M_RACE, "racecheck"), (M_SYNC, "synccheck"), (M_NAN, "nan")].iter().filter(|(b, _)| self.cfg.mode & b != 0).map(|x| x.1).collect();
        let v = json!({
            "tool": tool, "errors": errs, "error_sites": total, "dropped_sites": dropped,
            "launches_checked": self.stats.checked, "launches_unchecked": self.stats.skipped, "checked_by_kernel": self.stats.by_kernel,
            "budget_stop": self.budget_hit, "modules_patched": self.stats.patched_modules, "patch_failures": self.stats.patch_failures,
            "initcheck_shadow_bytes": self.stats.init_shadow_bytes, "initcheck_untracked_bytes": self.stats.init_untracked_bytes,
            "racecheck_capped_launches": self.stats.race_capped_launches, "modules": mods,
            "racecheck_global_shadow_bytes": self.stats.grace_shadow_bytes, "racecheck_global_untracked_bytes": self.stats.grace_untracked_bytes,
            "synccheck_unchecked_blocks": self.stats.sync_unchecked_blocks,
            "nan": self.nan, "nan_scanned_launches": self.stats.nan_scanned_launches, "nan_scanned_bytes": self.stats.nan_scanned_bytes, "nan_skipped_bytes": self.stats.nan_skipped_bytes,
            "api_errors": self.errors.iter().take(50).collect::<Vec<_>>(), "elapsed_s": self.t0.elapsed().as_secs_f64(),
        });
        let tmp = self.cfg.out.with_extension("tmp");
        if std::fs::write(&tmp, serde_json::to_vec_pretty(&v).unwrap_or_default()).is_ok() { let _ = std::fs::rename(&tmp, &self.cfg.out); }
    }
}

struct NanRange { start: u64, end: u64, kind: &'static str, lo: u64, hi: u64, dtype: Dtype }

#[derive(Clone, Copy, Debug, PartialEq)]
enum Dtype { F16, Bf16, F32, F64 }

impl Dtype {
    fn parse(s: &str) -> Option<Dtype> { match s { "f16" | "half" => Some(Dtype::F16), "bf16" => Some(Dtype::Bf16), "f32" | "float" => Some(Dtype::F32), "f64" | "double" => Some(Dtype::F64), _ => None } }
    fn from_sizes(mask: u32) -> Dtype { if mask == 8 { Dtype::F64 } else if mask == 2 { Dtype::F16 } else { Dtype::F32 } }
    fn size(self) -> u64 { match self { Dtype::F16 | Dtype::Bf16 => 2, Dtype::F32 => 4, Dtype::F64 => 8 } }
    fn name(self) -> &'static str { match self { Dtype::F16 => "f16", Dtype::Bf16 => "bf16", Dtype::F32 => "f32", Dtype::F64 => "f64" } }
    fn classify(self, b: &[u8]) -> Option<(&'static str, u64)> {
        let (bits, exp, man, sign, all) = match self {
            Dtype::F16 => { let x = u16::from_le_bytes([b[0], b[1]]) as u64; (x, (x >> 10) & 0x1f == 0x1f, x & 0x3ff, x >> 15, x == 0xffff) }
            Dtype::Bf16 => { let x = u16::from_le_bytes([b[0], b[1]]) as u64; (x, (x >> 7) & 0xff == 0xff, x & 0x7f, x >> 15, x == 0xffff) }
            Dtype::F32 => { let x = u32::from_le_bytes(b[..4].try_into().unwrap()) as u64; (x, (x >> 23) & 0xff == 0xff, x & 0x7f_ffff, x >> 31, x == 0xffff_ffff) }
            Dtype::F64 => { let x = u64::from_le_bytes(b[..8].try_into().unwrap()); (x, (x >> 52) & 0x7ff == 0x7ff, x & 0xf_ffff_ffff_ffff, x >> 63, x == u64::MAX) }
        };
        if !exp || all { return None; }
        Some((if man != 0 { "nan" } else if sign != 0 { "-inf" } else { "inf" }, bits))
    }
}

struct Hit { index: usize, what: &'static str, bits: u64 }

fn scan_nonfinite(buf: &[u8], t: Dtype) -> Option<Hit> {
    buf.chunks_exact(t.size() as usize).enumerate().find_map(|(i, c)| t.classify(c).map(|(what, bits)| Hit { index: i, what, bits }))
}

fn scan_count(buf: &[u8], t: Dtype) -> usize { buf.chunks_exact(t.size() as usize).filter(|c| t.classify(c).is_some()).count() }

fn static_smem(cubin: &[u8], kernel: &str) -> u64 {
    let want = format!(".nv.shared.{kernel}");
    let mut found = None;
    elf_sections(cubin, |name, size| if name == want { found = Some(size) });
    found.unwrap_or(if cubin.is_empty() { 48 << 10 } else { 0 })
}

fn elf_sections(d: &[u8], mut f: impl FnMut(&str, u64)) {
    let u16_ = |o: usize| d.get(o..o + 2).map(|b| u16::from_le_bytes([b[0], b[1]]) as usize);
    let u32_ = |o: usize| d.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as u64);
    let u64_ = |o: usize| d.get(o..o + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
    if d.len() < 64 || &d[..4] != b"\x7fELF" || d[4] != 2 { return; }
    let (Some(shoff), Some(shentsize), Some(shnum), Some(shstrndx)) = (u64_(0x28), u16_(0x3a), u16_(0x3c), u16_(0x3e)) else { return };
    let sh = |i: usize| shoff as usize + i * shentsize;
    let Some(stroff) = u64_(sh(shstrndx) + 0x18) else { return };
    for i in 0..shnum {
        let (Some(name), Some(size)) = (u32_(sh(i)), u64_(sh(i) + 0x20)) else { return };
        let s = d.get(stroff as usize + name as usize..).unwrap_or(&[]);
        let n = s.iter().position(|&b| b == 0).unwrap_or(0);
        f(std::str::from_utf8(&s[..n]).unwrap_or(""), size);
    }
}

unsafe extern "system" fn callback(_ud: P, domain: u32, cbid: u32, data: *const c_void) {
    if domain == DOM_DRIVER {
        let cb = &*(data as *const CallbackData);
        if cb.site != 0 || cb.params.is_null() { return; }
        let (f, smem) = match cbid {
            DRV_LAUNCH | DRV_LAUNCH_PTSZ => { let p = cb.params as *const u8; (*(p as *const usize), *(p.add(32) as *const u32)) }
            DRV_LAUNCH_EX | DRV_LAUNCH_EX_PTSZ => {
                let p = cb.params as *const *const u8;
                let cfg = *p;
                if cfg.is_null() { return; }
                (*(p.add(1) as *const usize), *(cfg.add(24) as *const u32))
            }
            _ => return,
        };
        LAST_SMEM.with(|l| l.set((f, smem)));
        return;
    }
    let Some(mut s) = st() else { return };
    match (domain, cbid) {
        (DOM_RESOURCE, CB_CTX_CREATED) => { let d = &*(data as *const ContextData); s.context_created(d.ctx, d.device); }
        (DOM_RESOURCE, CB_CTX_DESTROY_STARTING) => s.write_report(),
        (DOM_RESOURCE, CB_MODULE_LOADED) => s.module_loaded(&*(data as *const ModuleData)),
        (DOM_RESOURCE, CB_MODULE_UNLOAD) => s.write_report(),
        (DOM_RESOURCE, CB_DEV_ALLOC) | (DOM_RESOURCE, CB_ALLOC_ASYNC) => s.mem_alloc(&*(data as *const MemoryData), false),
        (DOM_RESOURCE, CB_HOST_ALLOC) => s.mem_alloc(&*(data as *const MemoryData), true),
        (DOM_RESOURCE, CB_DEV_FREE) | (DOM_RESOURCE, CB_HOST_FREE) | (DOM_RESOURCE, CB_FREE_ASYNC) => { let d = &*(data as *const MemoryData); s.mem_free(d.address); }
        (DOM_RESOURCE, CB_VIRT_RESERVE) => {
            let d = &*(data as *const VirtualRange);
            if d.size > 0 { s.allocs.insert(d.address, AllocInfo { end: d.address + d.size, shadow: 0, rshadow: 0, flags: 0, ctx: 0, kind: "virtual" }); s.alloc_ver += 1; }
        }
        (DOM_RESOURCE, CB_VIRT_RELEASE) => { let d = &*(data as *const VirtualRange); s.mem_free(d.address); }
        (DOM_LAUNCH, CB_LAUNCH_BEGIN) => s.launch(&*(data as *const LaunchData)),
        (DOM_LAUNCH, CB_LAUNCH_END) => s.launch_end(),
        (DOM_MEMCPY, CB_MEMCPY_STARTING) => {
            let d = &*(data as *const MemcpyData);
            if d.direction == DIR_H2D || d.direction == DIR_D2D || d.direction == 0 {
                let stream = if d.h_dst_stream.is_null() { d.h_api_stream } else { d.h_dst_stream };
                let rows = d.height.max(1) * d.depth.max(1);
                if rows > 1 && d.width > 0 && d.dst_pitch > 0 {
                    for r in 0..rows.min(65536) { s.mark_init(d.dst + r * d.dst_pitch, d.width, stream); }
                } else { s.mark_init(d.dst, d.size.max(d.width), stream); }
            }
        }
        (DOM_MEMSET, CB_MEMSET_STARTING) => {
            let d = &*(data as *const MemsetData);
            let w = d.width * d.element_size.max(1) as u64;
            let rows = d.height.max(1);
            if rows > 1 && d.pitch > 0 { for r in 0..rows.min(65536) { s.mark_init(d.address + r * d.pitch, w, d.h_stream); } } else { s.mark_init(d.address, w, d.h_stream); }
        }
        (DOM_SYNC, _) => s.synchronized(),
        _ => {}
    }
}

extern "C" fn at_exit() { if let Some(mut s) = st() { if s.unreported { s.write_report_ex(false); } } }
extern "C" { fn atexit(cb: extern "C" fn()) -> c_int; }

fn init() -> Result<(), String> {
    let cfg = Cfg::from_env()?;
    let api = Api::load()?;
    let mut sub: P = std::ptr::null_mut();
    unsafe {
        let r = (api.subscribe)(&mut sub, callback, std::ptr::null_mut());
        if r != 0 { return Err(format!("sanitizerSubscribe: {r}")); }
        for d in [DOM_RESOURCE, DOM_LAUNCH, DOM_SYNC, DOM_MEMCPY, DOM_MEMSET] {
            let r = (api.enable_domain)(1, sub, d);
            if r != 0 { return Err(format!("sanitizerEnableDomain({d}): {r}")); }
        }
        if cfg.mode & 4 != 0 {
            for c in [DRV_LAUNCH, DRV_LAUNCH_PTSZ, DRV_LAUNCH_EX, DRV_LAUNCH_EX_PTSZ] { (api.enable_callback)(1, sub, DOM_DRIVER, c); }
        }
    }
    let _ = std::fs::write(&cfg.out, b"{}");
    let s = State {
        api, cfg, sub, patch_image: None, ctxs: HashMap::new(), allocs: BTreeMap::new(), alloc_ver: 0, retired: vec![],
        modules: HashMap::new(), module_count: 0, funcs: HashMap::new(), launches: HashMap::new(), launch_seq: 0,
        first_check: None, budget_hit: false, stats: Stats::default(), errors: vec![], t0: Instant::now(), unreported: false, pending: None, nan: None,
    };
    let _ = s.sub;
    STATE.set(Mutex::new(s)).map_err(|_| "initialized twice".to_string())?;
    unsafe { atexit(at_exit) };
    Ok(())
}

#[no_mangle]
pub extern "C" fn InitializeInjection() -> c_int {
    match init() {
        Ok(()) => 1,
        Err(e) => { eprintln!("fta-sanitizer: {e}"); 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nan_scan_finds_first_nonfinite_f32() {
        let v: Vec<f32> = vec![1.0, 2.0, f32::INFINITY, f32::NAN];
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let h = scan_nonfinite(&b, Dtype::F32).unwrap();
        assert_eq!((h.index, h.what), (2, "inf"));
        assert_eq!(scan_count(&b, Dtype::F32), 2);
        let n: Vec<u8> = [0.5f32, -f32::INFINITY].iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(scan_nonfinite(&n, Dtype::F32).unwrap().what, "-inf");
    }

    #[test]
    fn nan_scan_ignores_all_ones_sentinel_and_finite() {
        let b: Vec<u8> = [-1i32, 7, 0].iter().flat_map(|x| x.to_le_bytes()).collect();
        assert!(scan_nonfinite(&b, Dtype::F32).is_none());
        let canon: Vec<u8> = [0u32, 0x7fff_ffff].iter().flat_map(|x| x.to_le_bytes()).collect();
        let h = scan_nonfinite(&canon, Dtype::F32).unwrap();
        assert_eq!((h.index, h.what, h.bits), (1, "nan", 0x7fff_ffff));
    }

    #[test]
    fn nan_scan_other_dtypes() {
        let d: Vec<u8> = [1.0f64, f64::NAN].iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(scan_nonfinite(&d, Dtype::F64).unwrap().index, 1);
        let h: Vec<u8> = [0x3c00u16, 0x7c00, 0x7e00].iter().flat_map(|x| x.to_le_bytes()).collect();
        let x = scan_nonfinite(&h, Dtype::F16).unwrap();
        assert_eq!((x.index, x.what), (1, "inf"));
        let bf: Vec<u8> = [0x3f80u16, 0x7fc0].iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(scan_nonfinite(&bf, Dtype::Bf16).unwrap().what, "nan");
    }

    #[test]
    fn dtype_from_access_sizes() {
        assert_eq!(Dtype::from_sizes(8), Dtype::F64);
        assert_eq!(Dtype::from_sizes(2), Dtype::F16);
        assert_eq!(Dtype::from_sizes(4 | 16), Dtype::F32);
        assert_eq!(Dtype::parse("bf16"), Some(Dtype::Bf16));
        assert_eq!(Dtype::parse("int"), None);
    }

    #[test]
    fn tool_names_map_to_modes() {
        std::env::set_var("FTA_SAN_TOOL", "synccheck,nan");
        assert_eq!(Cfg::from_env().unwrap().mode, M_SYNC | M_NAN);
        std::env::set_var("FTA_SAN_TOOL", "all");
        assert_eq!(Cfg::from_env().unwrap().mode, M_MEM | M_INIT | M_RACE | M_SYNC);
        std::env::set_var("FTA_SAN_TOOL", "bogus");
        assert!(Cfg::from_env().is_err());
        std::env::remove_var("FTA_SAN_TOOL");
    }

    #[test]
    fn view_layout_matches_device() {
        assert_eq!(std::mem::size_of::<View>(), 112);
        assert_eq!(std::mem::size_of::<DevAlloc>(), 32);
        assert_eq!(std::mem::size_of::<Wr>(), 24);
        assert_eq!(KIND_NAMES[8], "sync-divergent");
        assert_eq!(KIND_NAMES[12], "race-global-waw");
    }
}
