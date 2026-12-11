//! fta-nvml [--json] [--watch SECONDS] [--interval MS] [--device N]
//! Read-only: prints device info, one sample, and the processes using the GPU.
use fta_nvml::{Cfg, Nvml, Sampler};
use std::time::Duration;

fn main() {
    let mut a = std::env::args().skip(1);
    let (mut json, mut watch, mut interval, mut dev) = (false, 0.0f64, 100u64, 0u32);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--json" => json = true,
            "--watch" => watch = a.next().and_then(|v| v.parse().ok()).unwrap_or(1.0),
            "--interval" => interval = a.next().and_then(|v| v.parse().ok()).unwrap_or(100),
            "--device" => dev = a.next().and_then(|v| v.parse().ok()).unwrap_or(0),
            _ => { eprintln!("usage: fta-nvml [--json] [--watch SECONDS] [--interval MS] [--device N]"); std::process::exit(2) }
        }
    }
    if watch > 0.0 {
        let s = Sampler::start(Cfg { device: dev, interval: Duration::from_millis(interval), ..Default::default() })
            .unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
        std::thread::sleep(Duration::from_secs_f64(watch));
        let c = s.stop();
        if json { println!("{}", serde_json::to_string_pretty(&c).unwrap()); return; }
        println!("{} samples, sampler busy {:.2} ms total ({:.1} us/sample)", c.samples.len(), c.sampler_busy_ns as f64 / 1e6,
            c.sampler_busy_ns as f64 / 1e3 / c.samples.len().max(1) as f64);
        for s in &c.samples { println!("  sm={}MHz mem={}MHz {:.1}W {}C util={}%/{}% pcie rx/tx={:?}/{:?} KB/s throttle={:?}",
            s.sm_clock_mhz, s.mem_clock_mhz, s.power_w, s.temp_c, s.util_gpu, s.util_mem, s.pcie_rx_kbs, s.pcie_tx_kbs, s.throttle); }
        return;
    }
    let n = Nvml::load().unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
    let info = n.info(dev).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
    let d = n.device(dev).unwrap();
    let s = n.sample(d, fta_nvml::unix_ns(), true);
    let p = n.processes(d);
    if json {
        println!("{}", serde_json::json!({"info": info, "sample": s, "processes": p}));
        return;
    }
    println!("device {}: {} sm_{}{} driver {} CUDA {} mem {:.1} GiB, max SM {} MHz / mem {} MHz, power limit {:.0} W, PCIe gen{} x{}",
        info.index, info.name, info.sm.0, info.sm.1, info.driver, info.cuda, info.mem_total_b as f64 / (1u64 << 30) as f64,
        info.max_sm_clock_mhz, info.max_mem_clock_mhz, info.power_limit_w, info.pcie_gen, info.pcie_width);
    println!("sample: {}", serde_json::to_string(&s).unwrap());
    println!("processes ({}):", p.len());
    for x in &p { println!("  pid {:>6} {:<9} {:<40} mem={:?}", x.pid, x.kind, x.name, x.used_mem_b); }
}
