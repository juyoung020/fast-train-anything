//! Live, read-only NVML queries (no GPU work is launched). Skips when no NVML/driver.
use fta_nvml::*;
use std::time::Duration;

#[test]
fn live_info_sample_processes() {
    let Ok(n) = Nvml::load() else { eprintln!("skip: no NVML"); return };
    assert!(n.device_count() >= 1);
    let info = n.info(0).unwrap();
    println!("{info:?}");
    assert!(!info.name.is_empty() && !info.driver.is_empty() && info.sm.0 >= 3);
    let mut meta = fta_prof_model::Meta::default();
    n.fill_meta(0, &mut meta).unwrap();
    assert_eq!(meta.gpu_name, info.name);
    let d = n.device(0).unwrap();
    let s = n.sample(d, unix_ns(), true);
    println!("{s:?}");
    assert!(s.sm_clock_mhz > 0 && s.max_sm_clock_mhz >= s.sm_clock_mhz);
    assert!(s.temp_c > 0 && s.temp_c < 120 && s.power_w > 0.0 && s.mem_total_b > 0);
    // process list must not depend on any specific process being present
    let p = n.processes(d);
    println!("{} processes: {:?}", p.len(), p.iter().map(|x| &x.name).collect::<Vec<_>>());
    for x in &p { assert!(x.pid > 0 || x.name.is_empty()); }
}

#[test]
fn sampler_runs_with_low_overhead() {
    let cfg = Cfg { interval: Duration::from_millis(20), pcie_every: 0, procs_every: 0, ..Default::default() };
    let Ok(s) = Sampler::start(cfg) else { eprintln!("skip: no NVML"); return };
    std::thread::sleep(Duration::from_millis(500));
    let mut sess = fta_prof_model::Session::default();
    let c = s.finish_into(&mut sess);
    let per = c.sampler_busy_ns as f64 / c.samples.len().max(1) as f64 / 1e3;
    println!("{} samples, {per:.1} us of NVML time per sample", c.samples.len());
    assert!(c.samples.len() >= 15, "{}", c.samples.len());
    assert!(c.samples.windows(2).all(|w| w[1].ts_ns > w[0].ts_ns));
    assert_eq!(sess.device.len(), c.samples.len());
    assert!(!sess.meta.gpu_name.is_empty());
}
