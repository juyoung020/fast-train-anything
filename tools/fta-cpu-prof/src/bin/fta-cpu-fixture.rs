//! Test fixture target: `fta-cpu-fixture <busy|lock|sleep|mixed|oversub> <seconds>`.
//! Fixed-work modes for overhead benchmarks (print the work's own elapsed seconds on stdout):
//!   `fta-cpu-fixture work <threads> <units>`     — `units` blocks of 10k LCG steps split over threads
//!   `fta-cpu-fixture worklock <threads> <units>` — the same work, each block under one shared mutex
//!     plus a short sleep every 64 blocks (context switches, lock waits)
//!   With `FTA_FIXTURE_GATE=1` the work starts after one line on stdin (used by `fta-cpu-bench`).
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

#[inline(never)]
fn work_units(units: u64) -> u64 {
    let mut x: u64 = 1;
    for u in 0..units {
        for i in 0..10_000u64 { x = x.wrapping_mul(6364136223846793005).wrapping_add(i ^ u); }
        x = std::hint::black_box(x);
    }
    x
}

#[inline(never)]
fn work_locked(m: Arc<Mutex<u64>>, units: u64) {
    for u in 0..units {
        let mut g = m.lock().unwrap();
        *g = g.wrapping_add(work_units(1));
        drop(g);
        if u % 64 == 63 { std::thread::sleep(Duration::from_micros(200)); }
    }
}

fn fixed_work(locked: bool, threads: usize, units: u64) {
    if std::env::var_os("FTA_FIXTURE_GATE").is_some() {
        // benchmark gate: start the timed work only when the harness says so (profiler attached)
        let mut l = String::new();
        let _ = std::io::stdin().read_line(&mut l);
    }
    let t = Instant::now();
    let m = Arc::new(Mutex::new(0u64));
    let hs: Vec<_> = (0..threads).map(|i| {
        let per = units / threads as u64 + if (i as u64) < units % threads as u64 { 1 } else { 0 };
        let m = m.clone();
        std::thread::Builder::new().name(format!("work-{i}")).spawn(move || if locked { work_locked(m, per) } else { std::hint::black_box(work_units(per)); }).unwrap()
    }).collect();
    for h in hs { h.join().unwrap(); }
    println!("{:.6}", t.elapsed().as_secs_f64());
}

/// Allocates and frees 40 MiB buffers: above the Windows heap's VirtualAlloc threshold and above
/// glibc's maximum dynamic mmap threshold (32 MiB), so each one is a fresh OS mapping; prints bytes.
#[inline(never)]
fn alloc_big_buffers(until: Instant) -> u64 {
    let mut total = 0u64;
    while Instant::now() < until {
        const N: usize = 40 << 20;
        let mut v: Vec<u8> = Vec::with_capacity(N);
        unsafe { v.set_len(N) };
        v[0] = 1;
        v[N - 1] = 2;
        std::hint::black_box(&v);
        total += N as u64;
        drop(v);
        std::thread::sleep(Duration::from_micros(500));
    }
    total
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mode = a.get(1).map(|s| s.as_str()).unwrap_or("busy");
    if mode == "work" || mode == "worklock" {
        let threads: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(1);
        let units: u64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(1000);
        return fixed_work(mode == "worklock", threads.max(1), units);
    }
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
        "alloc" => {
            hs.push(std::thread::Builder::new().name("allocator".into()).spawn(move || { println!("alloc bytes {}", alloc_big_buffers(until)); }).unwrap());
        }
        _ => panic!("unknown mode"),
    }
    for h in hs { h.join().unwrap(); }
}
