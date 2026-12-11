//! Raw CUPTI FFI bindings (all public CUPTI C headers) + a safe dynamic loader.
//!
//! Bindings are produced by bindgen at build time when `$CUDA_PATH/extras/CUPTI/include` and
//! libclang are available; otherwise `src/pregenerated.rs` (CUDA 13.4) is used.
//! Every `cupti*` function is a method on [`ffi::CuptiLib`] (runtime-loaded, no link-time dep).
#![allow(non_upper_case_globals, non_camel_case_types, non_snake_case, dead_code, improper_ctypes, clippy::all)]

pub mod ffi {
    include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
}

use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use ffi::*;

/// NVTX callback IDs (domain CUPTI_CB_DOMAIN_NVTX) — the ones a tracer needs most.
pub mod nvtx_cbid {
    use super::ffi as f;
    pub const MARK_A: u32 = f::CUPTI_CBID_NVTX_nvtxMarkA as u32;
    pub const MARK_EX: u32 = f::CUPTI_CBID_NVTX_nvtxMarkEx as u32;
    pub const RANGE_PUSH_A: u32 = f::CUPTI_CBID_NVTX_nvtxRangePushA as u32;
    pub const RANGE_PUSH_W: u32 = f::CUPTI_CBID_NVTX_nvtxRangePushW as u32;
    pub const RANGE_PUSH_EX: u32 = f::CUPTI_CBID_NVTX_nvtxRangePushEx as u32;
    pub const RANGE_POP: u32 = f::CUPTI_CBID_NVTX_nvtxRangePop as u32;
    pub const RANGE_START_A: u32 = f::CUPTI_CBID_NVTX_nvtxRangeStartA as u32;
    pub const RANGE_START_EX: u32 = f::CUPTI_CBID_NVTX_nvtxRangeStartEx as u32;
    pub const RANGE_END: u32 = f::CUPTI_CBID_NVTX_nvtxRangeEnd as u32;
    pub const DOMAIN_RANGE_PUSH_EX: u32 = f::CUPTI_CBID_NVTX_nvtxDomainRangePushEx as u32;
    pub const DOMAIN_RANGE_POP: u32 = f::CUPTI_CBID_NVTX_nvtxDomainRangePop as u32;
}

#[derive(Debug)]
pub enum Error {
    NotFound(Vec<PathBuf>),
    Load(PathBuf, String),
    Cupti(&'static str, CUptiResult),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NotFound(p) => write!(f, "CUPTI library not found (searched {p:?}); set CUPTI_LIB"),
            Error::Load(p, e) => write!(f, "failed to load {}: {e}", p.display()),
            Error::Cupti(call, r) => write!(f, "{call} failed: CUPTI error {r}"),
        }
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

/// Loaded CUPTI library. Cheap to clone (Arc).
#[derive(Clone)]
pub struct Cupti {
    lib: Arc<CuptiLib>,
    path: PathBuf,
}

impl std::ops::Deref for Cupti {
    type Target = CuptiLib;
    fn deref(&self) -> &CuptiLib { &self.lib }
}

impl Cupti {
    /// Find and load the CUPTI shared library.
    /// Order: `$CUPTI_LIB` → CUDA toolkit (`$CUDA_PATH`/`$CUDA_HOME`, /usr/local/cuda) → system loader path.
    pub fn load() -> Result<Cupti> {
        let cands = candidates();
        let mut last = None;
        for c in &cands {
            if c.components().count() > 1 && !c.exists() { continue; }
            match Self::load_from(c) { Ok(l) => return Ok(l), Err(e) => last = Some(e) }
        }
        Err(last.unwrap_or(Error::NotFound(cands)))
    }

    pub fn load_from(path: &Path) -> Result<Cupti> {
        let lib = unsafe { CuptiLib::new(path.as_os_str()) }.map_err(|e| Error::Load(path.to_path_buf(), e.to_string()))?;
        Ok(Cupti { lib: Arc::new(lib), path: path.to_path_buf() })
    }

    pub fn path(&self) -> &Path { &self.path }
    pub fn raw(&self) -> &CuptiLib { &self.lib }

    /// Convert a CUPTI result into `Result`.
    pub fn check(&self, call: &'static str, r: CUptiResult) -> Result<()> {
        if r == CUPTI_SUCCESS { Ok(()) } else { Err(Error::Cupti(call, r)) }
    }

    pub fn version(&self) -> Result<u32> {
        let mut v = 0u32;
        let r = unsafe { self.lib.cuptiGetVersion(&mut v) };
        self.check("cuptiGetVersion", r)?;
        Ok(v)
    }

    pub fn error_string(&self, r: CUptiResult) -> String {
        let mut p: *const std::os::raw::c_char = std::ptr::null();
        unsafe {
            if self.lib.cuptiGetResultString(r, &mut p) == CUPTI_SUCCESS && !p.is_null() {
                return std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned();
            }
        }
        format!("CUPTI error {r}")
    }

    /// Timestamp in ns on the same clock as activity records.
    pub fn timestamp(&self) -> u64 {
        let mut t = 0u64;
        unsafe { self.lib.cuptiGetTimestamp(&mut t) };
        t
    }
}

/// Library search candidates (exposed for diagnostics/tests).
pub fn candidates() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(p) = std::env::var_os("CUPTI_LIB") { v.push(PathBuf::from(p)); }
    let mut roots: Vec<PathBuf> = ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"].iter().filter_map(|k| std::env::var_os(k)).map(PathBuf::from).collect();
    if cfg!(unix) { roots.push("/usr/local/cuda".into()); roots.push("/opt/cuda".into()); }
    for r in roots {
        let dirs: &[&str] = if cfg!(windows) { &["extras/CUPTI/lib/x64", "extras/CUPTI/lib64", "bin"] } else { &["extras/CUPTI/lib64", "lib64", "targets/x86_64-linux/lib", "targets/sbsa-linux/lib"] };
        for d in dirs {
            let dir = r.join(d);
            let mut found: Vec<PathBuf> = std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| {
                let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if cfg!(windows) { n.starts_with("cupti64_") && n.ends_with(".dll") } else { n == "libcupti.so" || n.starts_with("libcupti.so.") }
            }).collect();
            found.sort();
            found.reverse(); // newest version first
            v.extend(found);
        }
    }
    if cfg!(windows) { v.push("cupti64_2026.3.0.dll".into()); v.push("cupti.dll".into()); } else { v.push("libcupti.so".into()); v.push("libcupti.so.13".into()); }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn constants_and_layout() {
        assert_eq!(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, 10);
        assert_eq!(nvtx_cbid::RANGE_POP, CUPTI_CBID_NVTX_nvtxRangePop as u32);
        assert!(CUPTI_API_VERSION >= 130000);
        let k = CUpti_ActivityKernel13::default();
        assert_eq!(k.start, 0);
        assert!(std::mem::size_of::<CUpti_ActivityAPI>() >= 32);
    }
    #[test]
    fn candidates_nonempty() { assert!(!candidates().is_empty()); }
    /// Loading the DLL does not touch the GPU (no cuInit), so this is safe; skips if absent.
    #[test]
    fn load_if_present() {
        match Cupti::load() {
            Ok(c) => { let v = c.version().unwrap(); eprintln!("loaded {} version {v}", c.path().display()); assert!(v > 0); }
            Err(e) => eprintln!("skip: {e}"),
        }
    }
}
