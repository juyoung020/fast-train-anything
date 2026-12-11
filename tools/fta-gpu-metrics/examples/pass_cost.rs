fn main() {
    for m in fta_gpu_metrics::sets::full() {
        println!("{:>2} {m}", fta_gpu_metrics::estimate_passes("GB203", &[m]).unwrap());
    }
}
