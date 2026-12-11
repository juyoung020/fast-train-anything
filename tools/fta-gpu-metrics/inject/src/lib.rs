//! `CUDA_INJECTION64_PATH=<fta_gpu_metrics_inject.dll|.so>` entry point for fta-prof deep mode, and
//! for in-target PM sampling when chained from fta_gpu_trace (`FTA_GPU_METRICS_PM_OUT`).
//! Configuration: `FTA_GPU_METRICS_*` env (see `fta_gpu_metrics::deep`).

/// Called by the CUDA driver when loaded through `CUDA_INJECTION64_PATH`.
#[no_mangle]
pub extern "C" fn InitializeInjection() -> std::os::raw::c_int {
    // chained from fta_gpu_trace for PM sampling in the default pass (`fta_gpu_metrics::pmrun`)
    if fta_gpu_metrics::pmrun::init_from_env() { return 1; }
    match fta_gpu_metrics::deep::init(fta_gpu_metrics::deep::DeepCfg::from_env()) {
        Ok(()) => 1,
        Err(e) => { eprintln!("fta-gpu-metrics-inject: {e}"); 0 }
    }
}
