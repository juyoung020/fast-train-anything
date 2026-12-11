//! Measures the cost of one full sample (read-only NVML).
fn main() {
    let n = fta_nvml::Nvml::load().unwrap();
    let d = n.device(0).unwrap();
    for _ in 0..3 { n.sample(d, 0, false); }
    let t = std::time::Instant::now();
    for _ in 0..50 { n.sample(d, 0, false); }
    println!("full sample: {:.1} us", t.elapsed().as_secs_f64() * 1e6 / 50.0);
    fta_nvml::debug_call_costs(&n, d);
}
