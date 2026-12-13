#[no_mangle]
pub extern "C" fn InitializeInjection() -> std::os::raw::c_int {
    if fta_gpu_metrics::pmrun::init_from_env() { return 1; }
    match fta_gpu_metrics::deep::init(fta_gpu_metrics::deep::DeepCfg::from_env()) {
        Ok(()) => 1,
        Err(e) => { eprintln!("fta-gpu-metrics-inject: {e}"); 0 }
    }
}
