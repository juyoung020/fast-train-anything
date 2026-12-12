//! Clocks and calibration.
//!
//! Session timestamps are *host ns*: on Windows QueryPerformanceCounter scaled to ns (the clock
//! CUPTI and the ETW/CPU sampler use), elsewhere CLOCK_MONOTONIC_RAW. Two other clocks are
//! mapped onto it:
//! - **TSC** (`rdtsc`, used by the zone API because it costs a few ns): linear fit
//!   `host = a + (tsc - tsc0) * ns_per_tick` over (tsc, host) pairs. Each pair is the tightest of
//!   several `rdtsc; host; rdtsc` brackets. [`TscCal::quick`] takes two pairs 4 ms apart (< 10 ms
//!   total) at start; pairs added later (e.g. at flush) refine the slope and show drift.
//! - **GPU %globaltimer** (ns, used by kernel regions): offset measured by the region runtime
//!   (`include/fta_region.cuh`) with a host/GPU ping-pong through mapped memory, kept as
//!   `host = globaltimer + offset ± uncert`.

/// Raw TSC (x86_64) or the virtual counter (aarch64). Not serializing: ~6 ns on current x86.
#[inline(always)]
pub fn rdtsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe { core::arch::x86_64::_rdtsc() }
    #[cfg(target_arch = "aarch64")]
    unsafe { let v: u64; core::arch::asm!("mrs {}, cntvct_el0", out(reg) v); v }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    { host_ns() }
}

#[cfg(windows)]
mod sys {
    extern "system" {
        fn QueryPerformanceCounter(c: *mut i64) -> i32;
        fn QueryPerformanceFrequency(f: *mut i64) -> i32;
    }
    pub fn qpc() -> i64 { let mut c = 0i64; unsafe { QueryPerformanceCounter(&mut c) }; c }
    pub fn qpf() -> i64 {
        static F: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
        *F.get_or_init(|| { let mut f = 0i64; unsafe { QueryPerformanceFrequency(&mut f) }; f.max(1) })
    }
}

/// Host clock in ns (QPC on Windows, CLOCK_MONOTONIC_RAW elsewhere).
#[inline]
pub fn host_ns() -> u64 {
    #[cfg(windows)]
    {
        let (c, f) = (sys::qpc() as u128, sys::qpf() as u128);
        (c * 1_000_000_000 / f) as u64
    }
    #[cfg(unix)]
    {
        #[repr(C)]
        struct Ts { s: i64, ns: i64 }
        extern "C" { fn clock_gettime(id: i32, ts: *mut Ts) -> i32; }
        let mut t = Ts { s: 0, ns: 0 };
        unsafe { clock_gettime(4 /* CLOCK_MONOTONIC_RAW */, &mut t) };
        t.s as u64 * 1_000_000_000 + t.ns as u64
    }
}

/// One TSC/host pair: `tsc` is the midpoint of the bracket, `width` its size in ticks.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Pair { pub tsc: u64, pub ns: u64, pub width: u64 }

/// Tightest of `tries` brackets `rdtsc; host_ns; rdtsc`.
pub fn pair(tries: usize) -> Pair {
    let mut best = Pair { width: u64::MAX, ..Default::default() };
    for _ in 0..tries.max(1) {
        let a = rdtsc();
        let ns = host_ns();
        let b = rdtsc();
        let w = b.wrapping_sub(a);
        if w < best.width { best = Pair { tsc: a + w / 2, ns, width: w }; }
    }
    best
}

/// TSC -> host ns linear model.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TscCal {
    pub tsc0: u64,
    pub ns0: f64,
    pub ns_per_tick: f64,
    /// max |fit - pair| over the pairs (ns)
    pub resid_ns: f64,
    pub pairs: Vec<Pair>,
    /// Wall time spent in [`TscCal::quick`] (us).
    pub calib_us: f64,
}

impl TscCal {
    /// Start-up calibration: two tight pairs `gap_ms` apart (default use: 4 ms, < 10 ms total).
    pub fn quick(gap_ms: f64) -> TscCal {
        let t = std::time::Instant::now();
        let p0 = pair(32);
        let until = std::time::Instant::now() + std::time::Duration::from_secs_f64(gap_ms / 1e3);
        while std::time::Instant::now() < until { std::hint::spin_loop(); }
        let p1 = pair(32);
        let mut c = TscCal::fit(&[p0, p1]);
        c.calib_us = t.elapsed().as_secs_f64() * 1e6;
        c
    }

    /// Least-squares fit over all pairs (needs >= 2 with distinct TSC).
    pub fn fit(pairs: &[Pair]) -> TscCal {
        let n = pairs.len();
        if n < 2 { return TscCal { tsc0: pairs.first().map(|p| p.tsc).unwrap_or(0), ns0: pairs.first().map(|p| p.ns as f64).unwrap_or(0.0), ns_per_tick: 1.0, resid_ns: 0.0, pairs: pairs.to_vec(), calib_us: 0.0 }; }
        let tsc0 = pairs[0].tsc;
        let ns0 = pairs[0].ns;
        let xs: Vec<f64> = pairs.iter().map(|p| p.tsc.wrapping_sub(tsc0) as i64 as f64).collect();
        let ys: Vec<f64> = pairs.iter().map(|p| p.ns as i64 as f64 - ns0 as i64 as f64).collect();
        let (mx, my) = (xs.iter().sum::<f64>() / n as f64, ys.iter().sum::<f64>() / n as f64);
        let sxx: f64 = xs.iter().map(|x| (x - mx).powi(2)).sum();
        let sxy: f64 = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum();
        let k = if sxx > 0.0 { sxy / sxx } else { 1.0 };
        let b = my - k * mx;
        let resid = xs.iter().zip(&ys).map(|(x, y)| (b + k * x - y).abs()).fold(0.0, f64::max);
        TscCal { tsc0, ns0: ns0 as f64 + b, ns_per_tick: k, resid_ns: resid, pairs: pairs.to_vec(), calib_us: 0.0 }
    }

    pub fn add(&mut self, p: Pair) { let mut v = std::mem::take(&mut self.pairs); v.push(p); let us = self.calib_us; *self = TscCal::fit(&v); self.calib_us = us; }

    #[inline]
    pub fn to_ns(&self, tsc: u64) -> u64 { (self.ns0 + tsc.wrapping_sub(self.tsc0) as i64 as f64 * self.ns_per_tick).max(0.0) as u64 }
    pub fn tsc_hz(&self) -> f64 { if self.ns_per_tick > 0.0 { 1e9 / self.ns_per_tick } else { 0.0 } }
}

/// GPU %globaltimer -> host ns: `host = gt + offset`, with the half-width of the best bracket.
/// Several samples over time are linearly interpolated (drift between GPU and host clocks).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuCal {
    /// (host ns at sample, offset ns, half-width ns)
    pub samples: Vec<(u64, f64, f64)>,
}

impl GpuCal {
    pub fn offset_at(&self, gt: u64) -> f64 {
        let s = &self.samples;
        match s.len() {
            0 => 0.0,
            1 => s[0].1,
            _ => {
                let t = gt as f64 + s[0].1;
                let i = s.partition_point(|x| (x.0 as f64) < t).clamp(1, s.len() - 1);
                let (a, b) = (s[i - 1], s[i]);
                if b.0 == a.0 { return b.1; }
                let f = ((t - a.0 as f64) / (b.0 as f64 - a.0 as f64)).clamp(-1.0, 2.0);
                a.1 + f * (b.1 - a.1)
            }
        }
    }
    #[inline]
    pub fn to_host(&self, gt: u64) -> u64 { (gt as f64 + self.offset_at(gt)).max(0.0) as u64 }
    pub fn best_uncert(&self) -> Option<f64> { self.samples.iter().map(|s| s.2).reduce(f64::min) }
    pub fn mean_offset(&self) -> Option<f64> { (!self.samples.is_empty()).then(|| self.samples.iter().map(|s| s.1).sum::<f64>() / self.samples.len() as f64) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tsc_quick_calibration_is_fast_and_accurate() {
        let mut c = TscCal::quick(4.0);
        eprintln!("tsc {:.1} MHz, calib {:.0} us, resid {:.1} ns", c.tsc_hz() / 1e6, c.calib_us, c.resid_ns);
        assert!(c.calib_us < 10_000.0, "start-up calibration must take < 10 ms: {} us", c.calib_us);
        assert!(c.tsc_hz() > 1e8);
        // predict a host timestamp 50 ms later from the 4 ms calibration
        std::thread::sleep(std::time::Duration::from_millis(50));
        let p = pair(32);
        let err = c.to_ns(p.tsc) as f64 - p.ns as f64;
        eprintln!("prediction error after 50 ms: {err:.0} ns");
        assert!(err.abs() < 2_000.0, "{err}");
        c.add(p);
        let p2 = pair(32);
        let err2 = c.to_ns(p2.tsc) as f64 - p2.ns as f64;
        assert!(err2.abs() < 500.0, "{err2}");
        assert!(c.resid_ns < 500.0);
    }
    #[test]
    fn gpu_offset_interpolates() {
        let g = GpuCal { samples: vec![(1_000_000, 500.0, 300.0), (2_000_000, 700.0, 200.0)] };
        assert_eq!(g.to_host(1_000_000 - 500), 1_000_000);
        let mid = g.offset_at(1_500_000 - 600);
        assert!((mid - 600.0).abs() < 1.0, "{mid}");
        assert_eq!(g.best_uncert(), Some(200.0));
    }
}
