//! fta-sanitizer: correctness checks for CUDA kernels built on NVIDIA's public Compute Sanitizer API
//! (`sanitizer-public` library: callback, patching and memory APIs). The compute-sanitizer tool itself is
//! not used. Loaded with `CUDA_INJECTION64_PATH`; `fta-prof check` sets it up and reads the report.
//!
//! * memcheck  — global accesses outside every live allocation (incl. freed memory), misaligned global
//!   accesses. The faulting thread is stopped
//!   (`SANITIZER_PATCH_ERROR`) like compute-sanitizer's memcheck.
//! * initcheck — global loads of bytes never written by a kernel, memcpy or memset (1 shadow byte per
//!   device byte, budgeted).
//! * racecheck — shared-memory RAW / WAR / WAW hazards between threads of one block that are not ordered by a
//!   barrier (`__syncthreads`) or, inside a warp, by `__syncwarp`.
//!
//! Device-side checking runs in our patches (`patch.cu`, compiled at runtime by NVRTC + `ptxas
//! --compile-as-tools-patch`, cached per GPU arch). One error record per (kind, pc) goes to host-mapped
//! memory so it survives a dead context; hit counts live in a device hash table.
//!
//! Budget: `FTA_SAN_KERNEL` regex, `FTA_SAN_MAX_LAUNCHES` checked launches per kernel name,
//! `FTA_SAN_BUDGET_S` seconds after the first checked launch; afterwards kernels run unchecked (null userdata).
//! Env: `FTA_SAN_TOOL` (memcheck,initcheck,racecheck), `FTA_SAN_OUT` (report JSON), `FTA_SAN_MAX_ERRORS`,
//! `FTA_SAN_INIT_MB` (initcheck shadow budget), `FTA_SAN_RACE_MB` (racecheck shadow budget),
//! `FTA_SAN_ARCH` (e.g. sm_120; default: the device's), `FTA_SAN_CACHE` (patch cubin cache dir).
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

mod nvrtc;

type P = *mut c_void;
type SanResult = c_int;

// ---- Compute Sanitizer ABI (sanitizer_callbacks.h / sanitizer_patching.h, CUDA 13.x) ----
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

// device-side structures (must match patch.cu)
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DevAlloc { start: u64, end: u64, shadow: u64 }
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
}

pub const KIND_NAMES: [&str; 8] = ["?", "oob-global", "oob-shared", "uninit-read", "race-raw", "race-war", "race-waw", "misaligned"];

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
    arch: Option<String>,
    cache: PathBuf,
}

impl Cfg {
    fn from_env() -> Result<Cfg, String> {
        let g = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty());
        let num = |k: &str, d: f64| g(k).and_then(|s| s.parse::<f64>().ok()).unwrap_or(d);
        let mut mode = 0;
        for t in g("FTA_SAN_TOOL").unwrap_or_else(|| "memcheck".into()).split(',') {
            mode |= match t.trim() { "memcheck" => 1, "initcheck" => 2, "racecheck" => 4, "all" => 7, x => return Err(format!("unknown tool {x}")) };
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
            arch: g("FTA_SAN_ARCH"),
            cache,
        })
    }
}

#[derive(Clone)]
struct AllocInfo { end: u64, shadow: u64, flags: u32, ctx: usize, kind: &'static str }

/// Per-context device resources.
struct Ctx {
    view_ring: u64,          // device: RING Views (one per checked launch, round robin)
    errs_host: *mut DevErr,  // host-mapped error records
    err_count: u64,          // device: [count, dropped]
    seen: u64,               // device hash table
    seen_mask: u32,
    race_shadow: u64, race_epoch: u64, race_owner: u64, race_slots_max: u32, race_bytes: u64,
    table: u64, table_n: u32, table_cap: u32, table_ver: u64,
}
const RING: u64 = 4096;
const SEEN: u32 = 1 << 14;

struct FuncInfo { name: String, module: usize, pc: u64, size: u64 }

#[derive(Default)]
struct Stats { checked: u64, skipped: u64, by_kernel: BTreeMap<String, u64>, init_untracked_bytes: u64, init_shadow_bytes: u64, race_capped_launches: u64, patched_modules: u64, patch_failures: Vec<String> }

struct State {
    api: Api,
    cfg: Cfg,
    sub: P,
    patch_image: Option<Vec<u8>>,
    ctxs: HashMap<usize, Ctx>,
    allocs: BTreeMap<u64, AllocInfo>,
    alloc_ver: u64,
    retired: Vec<(usize, u64)>,
    modules: HashMap<usize, (usize, Vec<u8>)>, // module handle -> (index, cubin)
    module_count: usize,
    funcs: HashMap<usize, FuncInfo>,           // CUfunction -> info
    launches: HashMap<String, u64>,
    launch_seq: u32,
    first_check: Option<Instant>,
    budget_hit: bool,
    stats: Stats,
    errors: Vec<String>,
    t0: Instant,
    unreported: bool,
}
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
        // per-context device state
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
            // slots are sized per launch from this pool: shadow (16 B per shared word per slot) + epochs (8 KB per slot)
            race_bytes = self.cfg.race_budget.max(1 << 20);
            race_slots_max = 8192;
            race_shadow = self.dalloc(ctx, race_bytes as usize);
            race_epoch = self.dalloc(ctx, race_slots_max as usize * 1024 * 8);
            race_owner = self.dalloc(ctx, race_slots_max as usize * 8);
            self.dset(race_shadow, 0, race_bytes as usize, null);
            self.dset(race_epoch, 0, race_slots_max as usize * 1024 * 8, null);
            self.dset(race_owner, 0, race_slots_max as usize * 8, null);
        }
        self.ctxs.insert(ctx as usize, Ctx { view_ring, errs_host: eh as *mut DevErr, err_count, seen, seen_mask: SEEN - 1, race_shadow, race_epoch, race_owner, race_slots_max, race_bytes, table: 0, table_n: 0, table_cap: 0, table_ver: u64::MAX });
    }

    unsafe fn module_loaded(&mut self, d: &ModuleData) {
        if !self.ctxs.contains_key(&(d.ctx as usize)) { return; }
        let mut ok = true;
        let mut patch = |s: &mut State, id: u32, name: &str| {
            let n = CString::new(name).unwrap();
            let r = (s.api.patch_instructions)(id, d.module, n.as_ptr());
            if r != 0 { ok = false; s.stats.patch_failures.push(format!("{name}: {r}")); }
        };
        if self.cfg.mode & 3 != 0 { patch(self, INSTR_GLOBAL, "fta_global"); }
        if self.cfg.mode & 4 != 0 { patch(self, INSTR_SHARED, "fta_shared"); }
        if self.cfg.mode & 4 != 0 { patch(self, INSTR_BARRIER, "fta_barrier"); patch(self, INSTR_SYNCWARP, "fta_syncwarp"); }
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
                    // module globals start initialized from the cubin image
                    let v = if d.flags & MEM_FLAG_MODULE != 0 { 1 } else { 0 };
                    if shadow != 0 { self.dset(shadow, v, d.size as usize, d.h_stream); self.stats.init_shadow_bytes += d.size; }
                }
            } else { self.stats.init_untracked_bytes += d.size; }
        }
        let kind = if host { "host" } else if d.flags & MEM_FLAG_MODULE != 0 { "module" } else if d.flags & MEM_FLAG_MANAGED != 0 { "managed" } else { "device" };
        self.allocs.insert(d.address, AllocInfo { end: d.address + d.size, shadow, flags: d.flags, ctx: d.ctx as usize, kind });
        self.alloc_ver += 1;
    }
    fn mem_free(&mut self, addr: u64) {
        if let Some(a) = self.allocs.remove(&addr) {
            if a.shadow != 0 { self.retired.push((a.ctx, a.shadow)); self.stats.init_shadow_bytes -= a.end - addr; }
            self.alloc_ver += 1;
        }
    }
    /// Mark [addr, addr+len) of a tracked allocation as initialized (memcpy/memset into device memory).
    unsafe fn mark_init(&mut self, addr: u64, len: u64, stream: P) {
        if self.cfg.mode & 2 == 0 || len == 0 { return; }
        let Some((&start, a)) = self.allocs.range(..=addr).next_back() else { return };
        if a.shadow == 0 || addr >= a.end { return; }
        let (sh, n) = (a.shadow + (addr - start), len.min(a.end - addr));
        self.dset(sh, 1, n as usize, stream);
    }

    unsafe fn launch(&mut self, d: &LaunchData) {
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
        // allocation table (sorted by start), re-uploaded into a fresh buffer when allocations changed;
        // old buffers are freed at the next synchronization (kernels in flight may still read them)
        let ver = self.alloc_ver;
        if self.ctxs[&ctx_key].table_ver != ver {
            let rows: Vec<DevAlloc> = self.allocs.iter().map(|(s, a)| DevAlloc { start: *s, end: a.end, shadow: a.shadow }).collect();
            let need = rows.len().max(1) as u32;
            let (old, cap) = { let c = &self.ctxs[&ctx_key]; (c.table, c.table_cap) };
            let (buf, cap) = if old != 0 && cap >= need { (old, cap) } else {
                if old != 0 { self.retired.push((ctx_key, old)); }
                let cap = need.next_power_of_two().max(256);
                (self.dalloc(d.ctx, cap as usize * std::mem::size_of::<DevAlloc>()), cap)
            };
            // in-place rewrite is only safe for a fresh buffer: swap when kernels may be reading the old table
            let buf = if buf == old && old != 0 {
                self.retired.push((ctx_key, old));
                self.dalloc(d.ctx, cap as usize * std::mem::size_of::<DevAlloc>())
            } else { buf };
            self.h2d(buf, &rows, d.h_stream);
            let c = self.ctxs.get_mut(&ctx_key).unwrap();
            c.table = buf; c.table_n = rows.len() as u32; c.table_cap = cap; c.table_ver = ver;
        }
        // racecheck: shadow words per slot from this launch's shared memory size; slots = blocks, capped by the pool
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
        let c = &self.ctxs[&ctx_key];
        let v = View {
            allocs: c.table, n_allocs: c.table_n, mode: self.cfg.mode,
            errs: c.errs_host as u64, err_count: c.err_count, max_errs: self.cfg.max_errors, race_slots,
            seen: c.seen, seen_mask: c.seen_mask, race_words,
            race_shadow: c.race_shadow, race_epoch: c.race_epoch, race_owner: c.race_owner, launch_seq: self.launch_seq, pad: 0,
        };
        let slot = c.view_ring + (self.launch_seq as u64 % RING) * std::mem::size_of::<View>() as u64;
        self.h2d(slot, std::slice::from_ref(&v), d.h_stream);
        let r = (self.api.set_launch_data)(d.h_launch, d.function, d.h_stream, slot as *const c_void);
        self.ok(r, "sanitizerSetLaunchCallbackData");
    }

    unsafe fn synchronized(&mut self) {
        for (ctx, p) in std::mem::take(&mut self.retired) {
            let r = (self.api.free)(ctx as P, p as P);
            self.ok(r, "sanitizerFree");
        }
        self.write_report();
    }

    /// Report JSON (rewritten at every synchronization and at exit).
    fn write_report(&mut self) { self.write_report_ex(true) }
    /// `device`: false at process exit, when the CUDA driver may already be torn down (host-mapped records only).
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
                errs.push(json!({
                    "kind": kind, "access": if e.flags & 4 != 0 { "atomic" } else if e.flags & 2 != 0 { "write" } else { "read" }, "size": e.size,
                    "kernel": f.map(|f| f.name.clone()), "module": f.map(|f| f.module).filter(|m| *m != usize::MAX),
                    "pc": format!("{:#x}", e.pc), "func_offset": f.map(|f| e.pc - f.pc),
                    "address": if kind.starts_with("race") || kind == "oob-shared" { format!("smem+{:#x}", e.addr) } else { format!("{:#x}", e.addr) },
                    "block": e.b, "thread": e.t, "other_thread": if kind.starts_with("race") { Some(e.other) } else { None },
                    "shared_size": if kind == "oob-shared" { Some(e.other) } else { None },
                    "count": hits.get(&(i as u32)).copied().unwrap_or(1),
                    "alloc": if kind == "oob-global" && !near_end { None } else { alloc.filter(|_| !kind.starts_with("race") && kind != "oob-shared") },
                }));
            }
        }
        // cubins of modules that have errors, for post-hoc source lines (`fta-prof check` symbolizes them)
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
        let tool: Vec<&str> = [(1, "memcheck"), (2, "initcheck"), (4, "racecheck")].iter().filter(|(b, _)| self.cfg.mode & b != 0).map(|x| x.1).collect();
        let v = json!({
            "tool": tool, "errors": errs, "error_sites": total, "dropped_sites": dropped,
            "launches_checked": self.stats.checked, "launches_unchecked": self.stats.skipped, "checked_by_kernel": self.stats.by_kernel,
            "budget_stop": self.budget_hit, "modules_patched": self.stats.patched_modules, "patch_failures": self.stats.patch_failures,
            "initcheck_shadow_bytes": self.stats.init_shadow_bytes, "initcheck_untracked_bytes": self.stats.init_untracked_bytes,
            "racecheck_capped_launches": self.stats.race_capped_launches, "modules": mods,
            "api_errors": self.errors.iter().take(50).collect::<Vec<_>>(), "elapsed_s": self.t0.elapsed().as_secs_f64(),
        });
        let tmp = self.cfg.out.with_extension("tmp");
        if std::fs::write(&tmp, serde_json::to_vec_pretty(&v).unwrap_or_default()).is_ok() { let _ = std::fs::rename(&tmp, &self.cfg.out); }
    }
}

/// Static shared memory of `kernel` from its cubin (`.nv.shared.<kernel>` section size).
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
        // dynamic shared memory of the next launch on this thread (racecheck shadow sizing)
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
            // reserved VA ranges (cuMemAddressReserve, e.g. expandable segments): valid for memcheck, not initcheck
            let d = &*(data as *const VirtualRange);
            if d.size > 0 { s.allocs.insert(d.address, AllocInfo { end: d.address + d.size, shadow: 0, flags: 0, ctx: 0, kind: "virtual" }); s.alloc_ver += 1; }
        }
        (DOM_RESOURCE, CB_VIRT_RELEASE) => { let d = &*(data as *const VirtualRange); s.mem_free(d.address); }
        (DOM_LAUNCH, CB_LAUNCH_BEGIN) => s.launch(&*(data as *const LaunchData)),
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

// At exit the runtime may already have released the host-mapped error buffer: only touch it when a checked
// launch happened after the last report (no synchronization since), which the report would otherwise miss.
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
        first_check: None, budget_hit: false, stats: Stats::default(), errors: vec![], t0: Instant::now(), unreported: false,
    };
    let _ = s.sub;
    STATE.set(Mutex::new(s)).map_err(|_| "initialized twice".to_string())?;
    unsafe { atexit(at_exit) };
    Ok(())
}

/// Entry point called by the CUDA driver when loaded through `CUDA_INJECTION64_PATH`.
#[no_mangle]
pub extern "C" fn InitializeInjection() -> c_int {
    match init() {
        Ok(()) => 1,
        Err(e) => { eprintln!("fta-sanitizer: {e}"); 0 }
    }
}
