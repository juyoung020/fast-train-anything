//! Compile kernels/*.cu (with fta-core headers) when a CUDA toolkit exists; cfg `fta_cuda`.
fn main() {
    println!("cargo::rustc-check-cfg=cfg(fta_cuda)");
    let kernels = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let files = fta_core_build::cu_files(&kernels);
    match fta_core_build::toolkit() {
        Some(tk) => {
            if let Err(e) = fta_core_build::compile_cuda(&files, &fta_core_build::archs()) {
                panic!("{e}");
            }
            fta_core_build::link_runtime(&tk, &["cublasLt"]);
            println!("cargo:rustc-cfg=fta_cuda");
        }
        None => println!("cargo:warning=fta-embed: no CUDA toolkit: CPU-only encoder"),
    }
}
