//! Test fixture target: `fta-cpu-fixture <busy|lock|sleep|mixed|oversub> <seconds>`.
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[inline(never)]
fn hot_busy_loop(until: Instant) -> u64 {
    let mut x: u64 = 1;
    while Instant::now() < until {
        for i in 0..10_000u64 { x = x.wrapping_mul(6364136223846793005).wrapping_add(i); }
        std::hint::black_box(x);
    }
    x
}

#[inline(never)]
fn contended_worker(m: Arc<Mutex<u64>>, until: Instant) {
    while Instant::now() < until {
        let mut g = m.lock().unwrap();
        // hold the lock while working: other threads block in lock_contended
        let t = Instant::now() + Duration::from_micros(800);
        let mut x = *g;
        while Instant::now() < t { x = x.wrapping_mul(31).wrapping_add(7); }
        *g = std::hint::black_box(x);
    }
}

#[inline(never)]
fn sleepy_thread(until: Instant) {
    while Instant::now() < until { std::thread::sleep(Duration::from_millis(20)); }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mode = a.get(1).map(|s| s.as_str()).unwrap_or("busy");
    let secs: f64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(2.0);
    let until = Instant::now() + Duration::from_secs_f64(secs);
    let mut hs = vec![];
    match mode {
        "busy" => { std::hint::black_box(hot_busy_loop(until)); }
        "lock" => {
            let m = Arc::new(Mutex::new(0u64));
            for i in 0..4 { let m = m.clone(); hs.push(std::thread::Builder::new().name(format!("locker-{i}")).spawn(move || contended_worker(m, until)).unwrap()); }
        }
        "sleep" => { hs.push(std::thread::Builder::new().name("sleeper".into()).spawn(move || sleepy_thread(until)).unwrap()); sleepy_thread(until); }
        "mixed" => {
            hs.push(std::thread::Builder::new().name("sleeper".into()).spawn(move || sleepy_thread(until)).unwrap());
            hs.push(std::thread::Builder::new().name("busy".into()).spawn(move || { std::hint::black_box(hot_busy_loop(until)); }).unwrap());
        }
        "oversub" => {
            let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4) * 3;
            for i in 0..n { hs.push(std::thread::Builder::new().name(format!("spin-{i}")).spawn(move || { std::hint::black_box(hot_busy_loop(until)); }).unwrap()); }
        }
        _ => panic!("unknown mode"),
    }
    for h in hs { h.join().unwrap(); }
}
