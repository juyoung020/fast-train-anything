//! Generates CUPTI bindings with bindgen when CUDA headers + libclang are available,
//! otherwise falls back to the checked-in `src/pregenerated.rs`.
use std::path::{Path, PathBuf};

fn cuda_root() -> Option<PathBuf> {
    for k in ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"] {
        if let Ok(p) = std::env::var(k) { let p = PathBuf::from(p); if p.join("include/cuda.h").exists() { return Some(p); } }
    }
    for p in ["/usr/local/cuda", "/opt/cuda"] { let p = PathBuf::from(p); if p.join("include/cuda.h").exists() { return Some(p); } }
    None
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=wrapper.h");
    for k in ["CUDA_PATH", "CUDA_HOME", "LIBCLANG_PATH", "CUPTI_SYS_PREGENERATED"] { println!("cargo:rerun-if-env-changed={k}"); }
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("bindings.rs");
    if std::env::var_os("CUPTI_SYS_PREGENERATED").is_none() {
        if let Some(root) = cuda_root() {
            let cupti_inc = root.join("extras/CUPTI/include");
            if cupti_inc.join("cupti.h").exists() && generate(&root, &cupti_inc, &out) {
                println!("cargo:rustc-cfg=cupti_bindgen");
                println!("cargo:cupti_include={}", cupti_inc.display());
                return;
            }
        }
    }
    println!("cargo:warning=cupti-sys: using pregenerated bindings (CUDA headers or libclang not found)");
    std::fs::copy(Path::new("src/pregenerated.rs"), &out).expect("copy pregenerated bindings");
}

#[cfg(feature = "bindgen")]
fn generate(root: &Path, cupti_inc: &Path, out: &Path) -> bool {
    let r = std::panic::catch_unwind(|| {
        bindgen::Builder::default()
            .header("wrapper.h")
            .clang_arg(format!("-I{}", cupti_inc.display()))
            .clang_arg(format!("-I{}", root.join("include").display()))
            .allowlist_function("cupti.*")
            .allowlist_type("(CUpti|CUPTI|cupti|CUpti_|NV|Nvtx|nvtx).*")
            .allowlist_var("(CUPTI|cupti).*")
            .default_enum_style(bindgen::EnumVariation::Consts)
            .prepend_enum_name(false)
            .derive_default(true)
            .derive_debug(true)
            .layout_tests(false)
            .generate_comments(false)
            .dynamic_library_name("CuptiLib")
            .dynamic_link_require_all(false)
            .generate()
    });
    match r {
        Ok(Ok(b)) => { b.write_to_file(out).is_ok() }
        Ok(Err(e)) => { println!("cargo:warning=cupti-sys: bindgen failed: {e}"); false }
        Err(_) => { println!("cargo:warning=cupti-sys: libclang not available, skipping bindgen"); false }
    }
}
#[cfg(not(feature = "bindgen"))]
fn generate(_: &Path, _: &Path, _: &Path) -> bool { false }
