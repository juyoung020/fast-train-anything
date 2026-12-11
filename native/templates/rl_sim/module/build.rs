// Module crate build (generated project; template native/templates/rl_sim): compiles this
// module's slot kernels (kernels/*.cu, which include ../../gen/contract_gen.cuh) into a static
// library when fta-core was built with CUDA. The CUDA runtime itself is linked by fta-core.
fn main() {
    println!("cargo::rustc-check-cfg=cfg(fta_cuda)");
    println!("cargo:rerun-if-env-changed=DEP_FTA_CORE_CUDA");
    println!("cargo:rerun-if-changed={{gen_header}}");
    // slot headers carry UTF-8 text (technique menus); MSVC would read it in the ANSI codepage and
    // can swallow the line after a comment, so tell the host compiler the source is UTF-8
    if cfg!(windows) {
        let f = std::env::var("FTA_NVCC_FLAGS").unwrap_or_default();
        if !f.contains("/utf-8") {
            std::env::set_var("FTA_NVCC_FLAGS", format!("{f} -Xcompiler /utf-8"));
        }
    }
    let files = fta_core_build::cu_files("kernels");
    if std::env::var("DEP_FTA_CORE_CUDA").as_deref() == Ok("1") {
        if let Err(e) = fta_core_build::compile_cuda(&files, &fta_core_build::archs()) {
            panic!("{e}");
        }
        println!("cargo:rustc-cfg=fta_cuda");
    }
}
