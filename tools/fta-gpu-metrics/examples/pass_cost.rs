//! Host-only (no GPU, no counter permission): replay passes per metric on GB203.
//!   pass_cost              -> every metric of `sets::full()`, one per line
//!   pass_cost m1,m2,...    -> validity of each metric + passes for the whole list together
fn main() {
    let chip = std::env::var("FTA_CHIP").unwrap_or_else(|_| "GB203".into());
    match std::env::args().nth(1) {
        Some(list) => {
            let ms: Vec<&str> = list.split(',').filter(|s| !s.is_empty()).collect();
            let (ok, bad) = fta_gpu_metrics::validate_metrics(&chip, fta_gpu_metrics::host::ProfilerKind::Range, &ms).unwrap();
            for m in &ok { println!("{:>2} {m}", fta_gpu_metrics::estimate_passes(&chip, &[m]).unwrap()); }
            for m in &bad { println!("INVALID {m}"); }
            let okr: Vec<&str> = ok.iter().map(|s| s.as_str()).collect();
            println!("total passes for {} valid metrics: {}", okr.len(), fta_gpu_metrics::estimate_passes(&chip, &okr).unwrap());
        }
        None => for m in fta_gpu_metrics::sets::full() {
            println!("{:>2} {m}", fta_gpu_metrics::estimate_passes(&chip, &[m]).unwrap());
        },
    }
}
