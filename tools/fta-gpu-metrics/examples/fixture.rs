//! GPU fixture: launches the PTX `fta_copy` kernel over 1 GiB once.
//!   fixture            -> plain run (profile it with `ncu --csv ...`)
//!   fixture --self M,M -> profile the launch with our Range Profiler (kernel replay), print `metric=value`
//!   fixture --pc       -> PC-sample a few launches, print stall histogram
//!   fixture --sass     -> SASS metrics (binary patching) on one launch, per-kernel sums + per-PC values
//!   fixture --pm [M,M] -> PM-sample while launching (default sets::PM_DEFAULT), print sample count / max / mean
use fta_gpu_metrics::{ffi, range, sol::probe};

/// Warm-up launches before the measured one (plain and `--self` runs).
pub const WARM: usize = 10;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let c = ffi::cuda()?;
    let p = probe::load()?;
    // 1 GiB: the copy's last ~L2-size of writes may still be dirty in L2 when the range ends, so DRAM write
    // bytes vary by up to an L2 (~24 MB measured with 64 MiB, 12 % of ncu's own runs); at 1 GiB that tail is
    // ~2 % of the total and ours/ncu agree within ±5 % like the other metrics.
    let bytes = 1usize << 30;
    let (mut a, mut b) = (0u64, 0u64);
    unsafe {
        ffi::cu((c.cuMemAlloc)(&mut a, bytes), "alloc")?;
        ffi::cu((c.cuMemAlloc)(&mut b, bytes), "alloc")?;
        ffi::cu((c.cuMemsetD8)(a, 1, bytes), "memset")?;
        ffi::cu((c.cuCtxSynchronize)(), "sync")?;
    }
    let mut ctx = std::ptr::null_mut();
    unsafe { ffi::cu((c.cuCtxGetCurrent)(&mut ctx), "getcur")?; }
    let launch = || -> Result<(), String> {
        let (mut s, mut d, mut n4) = (a, b, (bytes / 16) as u64);
        let mut args = [&mut s as *mut _ as *mut std::ffi::c_void, &mut d as *mut _ as *mut _, &mut n4 as *mut _ as *mut _];
        unsafe { ffi::cu((c.cuLaunchKernel)(p.copy, p.sms * 8, 1, 1, 256, 1, 1, 0, std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut()), "launch") }
    };
    // Warm-up: the memory clock idles low between runs (kernel time was bimodal, 2.83 vs 3.26 ms); WARM copies
    // bring it up before the measured launch. ncu is told to skip them (`--launch-skip WARM`).
    if matches!(args.get(1).map(|s| s.as_str()), Some("--self") | None) {
        for _ in 0..WARM { launch()?; }
        unsafe { ffi::cu((c.cuCtxSynchronize)(), "sync")?; }
    }
    match args.get(1).map(|s| s.as_str()) {
        Some("--self") => {
            let ms: Vec<&str> = args[2].split(',').collect();
            let t = std::time::Instant::now();
            let mut rp = range::RangeProfiler::new(ctx, 0, &ms, range::RangeCfg::default())?;
            rp.start()?;
            launch()?;
            rp.stop()?;
            unsafe { ffi::cu((c.cuCtxSynchronize)(), "sync")?; }
            let res = rp.decode()?;
            eprintln!("passes={} ranges={} wall_ms={:.1}", rp.passes, res.len(), t.elapsed().as_secs_f64() * 1e3);
            for r in &res { println!("range={}", r.name); for (k, v) in &r.values { println!("{k}={v}"); } }
        }
        Some("--pc") => {
            let mut s = fta_gpu_metrics::pcsamp::PcSampler::enable(ctx, &Default::default())?;
            for _ in 0..20 { launch()?; }
            unsafe { ffi::cu((c.cuCtxSynchronize)(), "sync")?; }
            s.poll()?;
            let agg = s.disable()?;
            let mut ks = Vec::new();
            agg.fill(&mut ks);
            println!("total_samples={} dropped={}", agg.total_samples, agg.dropped_samples);
            for k in ks { println!("kernel={} samples={:?}", k.name, k.metrics.get("fta__pc_samples")); for (r, f) in k.stall { println!("  {r}={f:.3}"); } }
        }
        Some("--pm") => {
            let custom: Vec<&str> = args.get(2).map(|s| s.split(',').collect()).unwrap_or_default();
            let ms: &[&str] = if custom.is_empty() { fta_gpu_metrics::sets::PM_DEFAULT } else { &custom };
            let pm = fta_gpu_metrics::pmsamp::PmSampler::start(ms, &fta_gpu_metrics::pmsamp::PmCfg { interval_ns: 20_000, ..Default::default() })?;
            for _ in 0..200 { launch()?; }
            unsafe { ffi::cu((c.cuCtxSynchronize)(), "sync")?; }
            let s = pm.stop()?;
            println!("samples={} overflow={}", s.len(), s.overflow);
            for m in &s.metrics { let col = s.column(m).unwrap(); let mx = col.iter().cloned().fold(0.0, f64::max); println!("{m} max={mx:.1} mean={:.1}", col.iter().sum::<f64>() / col.len().max(1) as f64); }
        }
        Some("--sass") => {
            let mut sc = fta_gpu_metrics::sass::SassCollector::enable(ctx, 0, fta_gpu_metrics::sass::DEFAULT)?;
            launch()?;
            unsafe { ffi::cu((c.cuCtxSynchronize)(), "sync")?; }
            sc.flush()?;
            let agg = sc.disable()?;
            for (k, ms) in &agg.sums { for (m, v) in ms { println!("kernel={k} {m}={v}"); } }
            for (k, pcs) in &agg.pcs {
                println!("kernel={k} pcs={}", pcs.len());
                for ((crc, pc), ms) in pcs.iter().take(3) { println!("  crc={crc:x} pc=0x{pc:x} {ms:?}"); }
            }
        }
        _ => { launch()?; unsafe { ffi::cu((c.cuCtxSynchronize)(), "sync")?; } println!("ok"); }
    }
    Ok(())
}
