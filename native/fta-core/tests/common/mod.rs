#![allow(dead_code)]
use fta_core::stream::{Ctx, Device};
/// GPU tests run only with FTA_GPU_TESTS=1 (they are also `#[ignore = "gpu"]`).
pub fn gpu() -> Option<Ctx> {
    if std::env::var("FTA_GPU_TESTS").map(|v| v != "1").unwrap_or(true) {
        eprintln!("skip: FTA_GPU_TESTS!=1");
        return None;
    }
    assert!(fta_core::CUDA, "FTA_GPU_TESTS=1 but fta-core was built without CUDA");
    Some(Ctx::new(Device::Cuda(0)).expect("cuda ctx"))
}
pub fn cpu() -> Ctx {
    Ctx::new(Device::Cpu).unwrap()
}
/// Deterministic pseudo-random f32s in [-1, 1).
pub fn randv(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}
/// Median wall time (ms) of `f` measured with CUDA events over `iters` repetitions.
pub fn time_ms(ctx: &Ctx, s: &fta_core::stream::Stream, iters: usize, mut f: impl FnMut()) -> f64 {
    use fta_core::stream::Event;
    for _ in 0..3 {
        f();
    }
    let mut v = vec![];
    for _ in 0..5 {
        let a = Event::new(true, ctx.is_cpu()).unwrap();
        let b = Event::new(true, ctx.is_cpu()).unwrap();
        s.record_into(&a).unwrap();
        for _ in 0..iters {
            f();
        }
        s.record_into(&b).unwrap();
        b.sync().unwrap();
        v.push(a.elapsed_ms(&b).unwrap() as f64 / iters as f64);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[2]
}
/// Append one bench line to target/bench/<part>.txt (the parts/*.yaml numbers come from here).
pub fn bench_out(part: &str, line: &str) {
    println!("BENCH {part}: {line}");
    let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("parts").join("bench");
    let _ = std::fs::create_dir_all(&d);
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(d.join(format!("{part}.txt"))).unwrap();
    writeln!(f, "{line}").unwrap();
}
/// Tests that touch process-global state (the verify-mode read guard and access log in `io`, the
/// CUDA device, guard counters) hold this lock so `cargo test` can run them on parallel threads.
pub fn serial() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(|p| p.into_inner())
}
