// fta-gen build (generated project; template native/templates/rl_sim). Mirrors fta-core's CUDA
// decision: fta-core exports DEP_FTA_CORE_CUDA=1 when it linked the CUDA runtime.
fn main() {
    println!("cargo::rustc-check-cfg=cfg(fta_cuda)");
    println!("cargo:rerun-if-env-changed=DEP_FTA_CORE_CUDA");
    if std::env::var("DEP_FTA_CORE_CUDA").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=fta_cuda");
    }
}
