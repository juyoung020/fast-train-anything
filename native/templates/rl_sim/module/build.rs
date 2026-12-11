// Module crate build (generated project; template native/templates/rl_sim): compiles this
// module's slot kernels (kernels/*.cu, which include ../../gen/contract_gen.cuh) into a static
// library when fta-core was built with CUDA. The CUDA runtime itself is linked by fta-core.
fn main() {
    println!("cargo::rustc-check-cfg=cfg(fta_cuda)");
    println!("cargo:rerun-if-env-changed=DEP_FTA_CORE_CUDA");
    println!("cargo:rerun-if-changed={{gen_header}}");
    let files = fta_core_build::cu_files("kernels");
    if std::env::var("DEP_FTA_CORE_CUDA").as_deref() == Ok("1") {
        if let Err(e) = fta_core_build::compile_cuda(&files, &fta_core_build::archs()) {
            panic!("{e}");
        }
        println!("cargo:rustc-cfg=fta_cuda");
    }
}
