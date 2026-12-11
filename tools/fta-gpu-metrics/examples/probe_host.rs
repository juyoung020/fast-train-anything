fn main() {
    let chips = fta_gpu_metrics::supported_chips().unwrap();
    println!("chips: {chips:?}");
    let chip = std::env::args().nth(1).unwrap_or("GB203".into());
    let m = fta_gpu_metrics::list_metrics(&chip).unwrap();
    println!("{} base metrics for {chip}", m.len());
    for (n, t) in &m { println!("{n} {t:?}"); }
}
