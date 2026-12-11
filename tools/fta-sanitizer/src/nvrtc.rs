//! Patch compilation: NVRTC (-rdc, keeps extern device functions) -> PTX -> `ptxas --compile-as-tools-patch`
//! -> cubin, cached on disk by (source hash, arch). Same pipeline nvcc uses for `--compile-as-tools-patch`.
use std::ffi::{c_char, c_int, c_void, CString};
use std::path::{Path, PathBuf};

fn cuda_root() -> Option<PathBuf> {
    for k in ["CUDA_PATH", "CUDA_HOME"] { if let Ok(p) = std::env::var(k) { return Some(PathBuf::from(p)); } }
    if cfg!(windows) { None } else { Some(PathBuf::from("/usr/local/cuda")) }
}

fn fnv(s: &[u8]) -> u64 { s.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3)) }

pub fn patch_cubin(src: &str, arch: &str, cache: &Path) -> Result<Vec<u8>, String> {
    let key = format!("patch_{:016x}_{arch}.cubin", fnv(src.as_bytes()));
    let cached = cache.join(&key);
    if let Ok(b) = std::fs::read(&cached) { if b.starts_with(b"\x7fELF") { return Ok(b); } }
    let ptx = to_ptx(src, &arch.replace("sm_", "compute_"))?;
    std::fs::create_dir_all(cache).map_err(|e| e.to_string())?;
    let ptx_path = cache.join(format!("{key}.ptx"));
    std::fs::write(&ptx_path, &ptx).map_err(|e| e.to_string())?;
    let ptxas = cuda_root().map(|r| r.join("bin").join(if cfg!(windows) { "ptxas.exe" } else { "ptxas" })).filter(|p| p.exists()).unwrap_or_else(|| PathBuf::from("ptxas"));
    let tmp = cache.join(format!("{key}.{}.tmp", std::process::id()));
    let o = std::process::Command::new(&ptxas).args(["--compile-as-tools-patch", &format!("-arch={arch}"), "-m64"]).arg(&ptx_path).arg("-o").arg(&tmp)
        .output().map_err(|e| format!("{}: {e}", ptxas.display()))?;
    if !o.status.success() { return Err(format!("ptxas: {}", String::from_utf8_lossy(&o.stderr))); }
    let _ = std::fs::rename(&tmp, &cached);
    std::fs::read(&cached).map_err(|e| e.to_string())
}

fn nvrtc_lib() -> Result<libloading::Library, String> {
    let mut cands: Vec<PathBuf> = vec![];
    if let Some(r) = cuda_root() {
        for d in [r.join("bin").join("x64"), r.join("bin"), r.join("lib64")] {
            if let Ok(rd) = std::fs::read_dir(&d) {
                for e in rd.flatten() {
                    let n = e.file_name().to_string_lossy().to_string();
                    if (n.starts_with("nvrtc64_") && n.ends_with(".dll")) || n.starts_with("libnvrtc.so") { cands.push(e.path()); }
                }
            }
        }
    }
    cands.push(PathBuf::from(if cfg!(windows) { "nvrtc64_130_0.dll" } else { "libnvrtc.so" }));
    let mut last = String::new();
    for c in cands { match unsafe { libloading::Library::new(&c) } { Ok(l) => return Ok(l), Err(e) => last = format!("{}: {e}", c.display()) } }
    Err(format!("NVRTC not found ({last})"))
}

fn to_ptx(src: &str, arch: &str) -> Result<Vec<u8>, String> {
    let lib = nvrtc_lib()?;
    type Prog = *mut c_void;
    unsafe {
        let create: libloading::Symbol<unsafe extern "C" fn(*mut Prog, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int> = lib.get(b"nvrtcCreateProgram\0").map_err(|e| e.to_string())?;
        let compile: libloading::Symbol<unsafe extern "C" fn(Prog, c_int, *const *const c_char) -> c_int> = lib.get(b"nvrtcCompileProgram\0").map_err(|e| e.to_string())?;
        let log_size: libloading::Symbol<unsafe extern "C" fn(Prog, *mut usize) -> c_int> = lib.get(b"nvrtcGetProgramLogSize\0").map_err(|e| e.to_string())?;
        let log: libloading::Symbol<unsafe extern "C" fn(Prog, *mut c_char) -> c_int> = lib.get(b"nvrtcGetProgramLog\0").map_err(|e| e.to_string())?;
        let ptx_size: libloading::Symbol<unsafe extern "C" fn(Prog, *mut usize) -> c_int> = lib.get(b"nvrtcGetPTXSize\0").map_err(|e| e.to_string())?;
        let ptx: libloading::Symbol<unsafe extern "C" fn(Prog, *mut c_char) -> c_int> = lib.get(b"nvrtcGetPTX\0").map_err(|e| e.to_string())?;
        let destroy: libloading::Symbol<unsafe extern "C" fn(*mut Prog) -> c_int> = lib.get(b"nvrtcDestroyProgram\0").map_err(|e| e.to_string())?;
        let csrc = CString::new(src).unwrap();
        let name = CString::new("fta_patch.cu").unwrap();
        let mut p: Prog = std::ptr::null_mut();
        if create(&mut p, csrc.as_ptr(), name.as_ptr(), 0, std::ptr::null(), std::ptr::null()) != 0 { return Err("nvrtcCreateProgram failed".into()); }
        let opts: Vec<CString> = [format!("--gpu-architecture={arch}"), "-rdc=true".into(), "-default-device".into()].into_iter().map(|s| CString::new(s).unwrap()).collect();
        let optp: Vec<*const c_char> = opts.iter().map(|s| s.as_ptr()).collect();
        let r = compile(p, optp.len() as c_int, optp.as_ptr());
        if r != 0 {
            let mut n = 0usize; log_size(p, &mut n);
            let mut b = vec![0u8; n.max(1)]; log(p, b.as_mut_ptr() as *mut c_char);
            destroy(&mut p);
            return Err(format!("nvrtc: {}", String::from_utf8_lossy(&b)));
        }
        let mut n = 0usize; ptx_size(p, &mut n);
        let mut b = vec![0u8; n]; ptx(p, b.as_mut_ptr() as *mut c_char);
        destroy(&mut p);
        while b.last() == Some(&0) { b.pop(); }
        Ok(b)
    }
}
