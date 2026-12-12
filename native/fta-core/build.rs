//! fta-core build (T0, frozen): compile kernels/*.cu when there are any, link the CUDA runtime
//! when a toolkit exists (cfg `fta_cuda`), and export the kernel headers to dependents
//! (`DEP_FTA_CORE_INCLUDE`, `DEP_FTA_CORE_CUDA`). Without a toolkit (or with FTA_NO_CUDA=1) the
//! crate builds its CPU path only.
fn main() {
    println!("cargo::rustc-check-cfg=cfg(fta_cuda)");
    let kernels = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    println!("cargo:include={}", kernels.display());
    let files = fta_core_build::cu_files(&kernels);
    match fta_core_build::toolkit() {
        Some(tk) => {
            if let Err(e) = fta_core_build::compile_cuda(&files, &fta_core_build::archs()) {
                panic!("{e}");
            }
            fta_core_build::link_runtime(&tk, &["cublasLt"]);
            println!("cargo:rustc-cfg=fta_cuda");
            println!("cargo:cuda=1");
        }
        None => {
            println!("cargo:cuda=0");
            println!("cargo:warning=fta-core: no CUDA toolkit (or FTA_NO_CUDA=1): CPU-only build");
        }
    }
}
