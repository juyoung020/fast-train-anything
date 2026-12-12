//! Build-script helper for CUDA crates (fta-core and generated module crates).
//!
//! ```ignore
//! // build.rs
//! fn main() {
//!     let files = fta_core_build::cu_files("kernels");
//!     match fta_core_build::toolkit() {
//!         Some(tk) => {
//!             fta_core_build::compile_cuda(&files, &fta_core_build::archs()).unwrap();
//!             fta_core_build::link_runtime(&tk, &[]);
//!             println!("cargo:rustc-cfg=fta_cuda");
//!         }
//!         None => println!("cargo:warning=CUDA toolkit not found: CPU-only build"),
//!     }
//! }
//! ```
//!
//! Environment: `FTA_NO_CUDA=1` (behave as if no toolkit), `FTA_CUDA_ARCHS` (e.g. `sm_120` or
//! `native`; default `sm_80;sm_89;sm_90;sm_120`), `CUDA_PATH` (toolkit root; else `nvcc` on PATH),
//! `FTA_NVCC_FLAGS` (extra flags, space-separated). On Windows without `cl.exe` on PATH the MSVC
//! environment is taken from `vcvars64.bat` (found with vswhere) once and cached in OUT_DIR.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Default targets: Ampere, Ada, Hopper, Blackwell consumer (the plan's first target is sm_120).
pub const DEFAULT_ARCHS: &[&str] = &["sm_80", "sm_89", "sm_90", "sm_120"];

#[derive(Debug, Clone)]
pub struct Toolkit {
    pub root: PathBuf,
    pub nvcc: PathBuf,
    pub lib_dir: PathBuf,
    pub include_dir: PathBuf,
}

fn exe(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    }
}

fn which(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(exe(name))).find(|p| p.is_file())
}

/// The CUDA toolkit, or None when absent or `FTA_NO_CUDA` is set.
pub fn toolkit() -> Option<Toolkit> {
    println!("cargo:rerun-if-env-changed=FTA_NO_CUDA");
    println!("cargo:rerun-if-env-changed=FTA_FMAD");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    if std::env::var("FTA_NO_CUDA").map(|v| !v.is_empty() && v != "0").unwrap_or(false) {
        return None;
    }
    let root = match std::env::var_os("CUDA_PATH").map(PathBuf::from).filter(|r| r.join("bin").join(exe("nvcc")).is_file()) {
        Some(r) => r,
        None => which("nvcc")?.parent()?.parent()?.to_path_buf(),
    };
    let nvcc = root.join("bin").join(exe("nvcc"));
    let lib_dir = if cfg!(windows) { root.join("lib").join("x64") } else if root.join("lib64").is_dir() { root.join("lib64") } else { root.join("lib") };
    Some(Toolkit { include_dir: root.join("include"), nvcc, lib_dir, root })
}

/// Target archs: `FTA_CUDA_ARCHS` (`;` or `,` separated) or [`DEFAULT_ARCHS`].
pub fn archs() -> Vec<String> {
    println!("cargo:rerun-if-env-changed=FTA_CUDA_ARCHS");
    match std::env::var("FTA_CUDA_ARCHS") {
        Ok(v) if !v.trim().is_empty() => v.split([';', ',']).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
        _ => DEFAULT_ARCHS.iter().map(|s| s.to_string()).collect(),
    }
}

/// Sorted `*.cu` files directly in `dir` (empty when the dir is missing).
pub fn cu_files(dir: impl AsRef<Path>) -> Vec<PathBuf> {
    let dir = dir.as_ref();
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().map(|x| x == "cu").unwrap_or(false)).collect()).unwrap_or_default();
    v.sort();
    v
}

fn gencode(archs: &[impl AsRef<str>]) -> Vec<String> {
    let mut v = vec![];
    for (i, a) in archs.iter().enumerate() {
        let a = a.as_ref();
        if a == "native" || a == "all" || a == "all-major" {
            v.push(format!("-arch={a}"));
            continue;
        }
        let n = a.trim_start_matches("sm_").trim_start_matches("compute_");
        // SASS for every arch; PTX of the newest so newer GPUs can JIT
        let code = if i + 1 == archs.len() { format!("[sm_{n},compute_{n}]") } else { format!("sm_{n}") };
        v.push("-gencode".into());
        v.push(format!("arch=compute_{n},code={code}"));
    }
    v
}

/// MSVC environment for nvcc on Windows (empty map when cl.exe is already on PATH or off Windows).
fn msvc_env() -> Result<BTreeMap<String, String>, String> {
    if !cfg!(windows) || which("cl").is_some() {
        return Ok(BTreeMap::new());
    }
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").map_err(|_| "OUT_DIR not set (call from build.rs)")?);
    let cache = out_dir.join("msvc_env.txt");
    let text = match std::fs::read_to_string(&cache) {
        Ok(t) => t,
        Err(_) => {
            let vswhere = PathBuf::from(std::env::var("ProgramFiles(x86)").unwrap_or_else(|_| r"C:\Program Files (x86)".into())).join(r"Microsoft Visual Studio\Installer\vswhere.exe");
            let o = Command::new(&vswhere)
                .args(["-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"])
                .output()
                .map_err(|e| format!("cl.exe not on PATH and vswhere failed ({}): {e}; install Visual Studio C++ build tools", vswhere.display()))?;
            let vs = String::from_utf8_lossy(&o.stdout).lines().next().unwrap_or("").trim().to_string();
            if vs.is_empty() {
                return Err("no Visual Studio with C++ tools found (vswhere); nvcc needs cl.exe".into());
            }
            let bat = PathBuf::from(&vs).join(r"VC\Auxiliary\Build\vcvars64.bat");
            let script = out_dir.join("fta_vcvars.cmd");
            std::fs::write(&script, format!("@call \"{}\" >nul\r\n@set\r\n", bat.display())).map_err(|e| e.to_string())?;
            let o = Command::new("cmd").arg("/c").arg(&script).output().map_err(|e| format!("vcvars64: {e}"))?;
            if !o.status.success() {
                return Err(format!("vcvars64.bat failed: {}", String::from_utf8_lossy(&o.stderr)));
            }
            let t = String::from_utf8_lossy(&o.stdout).to_string();
            let _ = std::fs::write(&cache, &t);
            t
        }
    };
    Ok(text.lines().filter_map(|l| l.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect())
}

/// Compile `files` for `archs` into the static library `<crate name>_cuda` in OUT_DIR and emit the
/// cargo link lines for it. Include path: each file's directory, `DEP_FTA_CORE_INCLUDE` (fta-core
/// headers, when the calling crate depends on fta-core) and the toolkit. Returns Ok(false) without
/// a toolkit (the caller builds its CPU path). Compiles files in parallel.
pub fn compile_cuda(files: &[PathBuf], archs: &[impl AsRef<str>]) -> Result<bool, String> {
    let Some(tk) = toolkit() else { return Ok(false) };
    if files.is_empty() {
        return Ok(true);
    }
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").map_err(|_| "OUT_DIR not set (call from build.rs)")?);
    let name = format!("{}_cuda", std::env::var("CARGO_PKG_NAME").unwrap_or_else(|_| "fta".into()).replace('-', "_"));
    let env = msvc_env()?;
    let mut inc: Vec<PathBuf> = files.iter().filter_map(|f| f.parent().map(Path::to_path_buf)).collect();
    println!("cargo:rerun-if-env-changed=DEP_FTA_CORE_INCLUDE");
    if let Some(d) = std::env::var_os("DEP_FTA_CORE_INCLUDE") {
        inc.push(PathBuf::from(d));
    }
    inc.sort();
    inc.dedup();
    for d in &inc {
        // headers too
        if let Ok(rd) = std::fs::read_dir(d) {
            for e in rd.flatten() {
                if e.path().extension().map(|x| x == "cuh" || x == "h").unwrap_or(false) {
                    println!("cargo:rerun-if-changed={}", e.path().display());
                }
            }
        }
    }
    println!("cargo:rerun-if-env-changed=FTA_NVCC_FLAGS");
    let extra: Vec<String> = std::env::var("FTA_NVCC_FLAGS").unwrap_or_default().split_whitespace().map(String::from).collect();
    let debug = std::env::var("PROFILE").map(|p| p == "debug").unwrap_or(false);
    let gc = gencode(archs);
    let obj_ext = if cfg!(windows) { "obj" } else { "o" };
    let jobs: Vec<(PathBuf, PathBuf)> = files
        .iter()
        .map(|f| {
            println!("cargo:rerun-if-changed={}", f.display());
            (f.clone(), out_dir.join(format!("{}.{obj_ext}", f.file_stem().unwrap().to_string_lossy())))
        })
        .collect();
    let results: Vec<Result<(), String>> = std::thread::scope(|s| {
        let hs: Vec<_> = jobs
            .iter()
            .map(|(src, obj)| {
                let (tk, env, inc, extra, gc) = (&tk, &env, &inc, &extra, &gc);
                s.spawn(move || -> Result<(), String> {
                    let mut c = Command::new(&tk.nvcc);
                    c.envs(env).args(["-c", "-std=c++17", "--expt-relaxed-constexpr", "-lineinfo"]).arg(if debug { "-O1" } else { "-O3" });
                    // no implicit a*b+c contraction: the reference (numpy/torch CPU) rounds every op, and L2
                    // must follow its trajectory bit-for-bit up to the horizon. Slots call fma() explicitly
                    // where it is wanted. FTA_FMAD=1 restores nvcc's default.
                    if std::env::var("FTA_FMAD").map(|v| v != "1").unwrap_or(true) {
                        c.arg("--fmad=false");
                    }
                    if cfg!(windows) {
                        c.args(["-Xcompiler", "/MD"]);
                    } else {
                        c.args(["-Xcompiler", "-fPIC"]);
                    }
                    c.args(gc).args(extra);
                    for d in inc {
                        c.arg(format!("-I{}", d.display()));
                    }
                    c.arg("-o").arg(obj).arg(src);
                    let o = c.output().map_err(|e| format!("nvcc: {e}"))?;
                    if !o.status.success() {
                        return Err(format!("nvcc failed on {}:\n{}{}", src.display(), String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)));
                    }
                    Ok(())
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("nvcc thread panicked".into()))).collect()
    });
    let errs: Vec<String> = results.into_iter().filter_map(Result::err).collect();
    if !errs.is_empty() {
        return Err(errs.join("\n"));
    }
    let lib = out_dir.join(if cfg!(windows) { format!("{name}.lib") } else { format!("lib{name}.a") });
    let o = Command::new(&tk.nvcc).envs(&env).arg("--lib").arg("-o").arg(&lib).args(jobs.iter().map(|(_, o)| o)).output().map_err(|e| format!("nvcc --lib: {e}"))?;
    if !o.status.success() {
        return Err(format!("nvcc --lib failed:\n{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)));
    }
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static={name}");
    Ok(true)
}

/// Link the CUDA runtime (static), the driver API and `extra` toolkit libraries (e.g. `cublasLt`).
pub fn link_runtime(tk: &Toolkit, extra: &[&str]) {
    println!("cargo:rustc-link-search=native={}", tk.lib_dir.display());
    println!("cargo:rustc-link-lib=static=cudart_static");
    println!("cargo:rustc-link-lib=dylib=cuda");
    for l in extra {
        println!("cargo:rustc-link-lib=dylib={l}");
    }
    if !cfg!(windows) {
        for l in ["dl", "rt", "pthread", "stdc++"] {
            println!("cargo:rustc-link-lib=dylib={l}");
        }
    }
}
