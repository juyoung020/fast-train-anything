//! Measurement-time control: wall-clock budget and steady-state auto-stop.
//! Steady state: drop warm-up steps, then stop once the coefficient of variation of the
//! last `window` step durations is below `cv` (default 2 %, window 20).
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct SteadyCfg {
    pub warmup: usize,
    pub window: usize,
    pub cv: f64,
}
impl Default for SteadyCfg {
    fn default() -> Self { SteadyCfg { warmup: 5, window: 20, cv: 0.02 } }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stop {
    Continue,
    Steady { steps: usize, cv: f64, mean_ns: f64 },
    Budget,
    Exited,
}

impl Stop {
    pub fn label(&self) -> String {
        match self {
            Stop::Continue => "running".into(),
            Stop::Steady { steps, cv, .. } => format!("steady-state after {steps} steps (cv {:.2}%)", cv * 100.0),
            Stop::Budget => "budget".into(),
            Stop::Exited => "target exited".into(),
        }
    }
}

/// CV of the last `window` steps after `warmup`, if enough steps exist.
pub fn window_cv(steps_ns: &[u64], c: &SteadyCfg) -> Option<(f64, f64)> {
    if steps_ns.len() < c.warmup + c.window { return None; }
    let w = &steps_ns[steps_ns.len() - c.window..];
    let mean = w.iter().map(|&x| x as f64).sum::<f64>() / w.len() as f64;
    if mean <= 0.0 { return None; }
    let var = w.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / (w.len() - 1).max(1) as f64;
    Some((var.sqrt() / mean, mean))
}

/// Stop when (a) the last `window` steps have CV < `cv`, or (b) for jittery steps, at least
/// 100 post-warm-up steps whose mean is known to ±2 % (95 % CI half-width).
pub fn steady(steps_ns: &[u64], c: &SteadyCfg) -> Stop {
    // level shifts: the window must lie after the last detected change point
    let tail_start = steps_ns.len().saturating_sub(2000);
    let cps = change_points(&steps_ns[tail_start..]);
    if let Some(&last) = cps.last() {
        let after = &steps_ns[tail_start + last..];
        if after.len() < c.window { return Stop::Continue; }
    }
    match window_cv(steps_ns, c) {
        Some((cv, mean)) if cv < c.cv => return Stop::Steady { steps: steps_ns.len(), cv, mean_ns: mean },
        None => return Stop::Continue,
        _ => {}
    }
    let post = &steps_ns[c.warmup.min(steps_ns.len())..];
    if post.len() >= 100 {
        let n = post.len() as f64;
        let mean = post.iter().map(|&x| x as f64).sum::<f64>() / n;
        let sd = (post.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        if mean > 0.0 && 1.96 * sd / n.sqrt() / mean < 0.02 { return Stop::Steady { steps: steps_ns.len(), cv: sd / mean, mean_ns: mean }; }
    }
    Stop::Continue
}

/// Mean-shift change points (indices where a new level starts) by binary segmentation on
/// log step times with a BIC penalty. Noise is estimated robustly from first differences (MAD),
/// so a few outliers do not create change points. O(n log n) with prefix sums.
pub fn change_points(x: &[u64]) -> Vec<usize> {
    let n = x.len();
    if n < 8 { return vec![]; }
    let raw: Vec<f64> = x.iter().map(|&v| (v.max(1) as f64).ln()).collect();
    // rolling median of 5: isolated outliers (GC pause, page fault) are not level shifts
    let y: Vec<f64> = (0..n).map(|i| { let (a, b) = (i.saturating_sub(2), (i + 3).min(n)); let mut w = raw[a..b].to_vec(); w.sort_by(|p, q| p.partial_cmp(q).unwrap()); w[w.len() / 2] }).collect();
    let mut d: Vec<f64> = raw.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
    d.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let sigma = (d[d.len() / 2] * 1.4826 / std::f64::consts::SQRT_2).max(1e-4);
    let pen = 2.0 * sigma * sigma * (n as f64).ln() * 2.0;
    let mut cs = vec![0.0; n + 1];
    let mut cs2 = vec![0.0; n + 1];
    for i in 0..n { cs[i + 1] = cs[i] + y[i]; cs2[i + 1] = cs2[i] + y[i] * y[i]; }
    let sse = |a: usize, b: usize| { let m = (b - a) as f64; cs2[b] - cs2[a] - (cs[b] - cs[a]).powi(2) / m };
    let mut out = vec![];
    let mut todo = vec![(0usize, n)];
    while let Some((a, b)) = todo.pop() {
        if b - a < 10 { continue; }
        let whole = sse(a, b);
        let mut best = (0.0, 0);
        for k in a + 5..=b - 5 { let g = whole - sse(a, k) - sse(k, b); if g > best.0 { best = (g, k); } }
        // a level change must also be large enough to matter (>= 1.5 % of the step time)
        let shift = ((cs[best.1] - cs[a]) / (best.1 - a).max(1) as f64 - (cs[b] - cs[best.1]) / (b - best.1).max(1) as f64).abs();
        if best.0 > pen && shift >= 0.015 { out.push(best.1); todo.push((a, best.1)); todo.push((best.1, b)); }
    }
    out.sort_unstable();
    out
}

/// Wall-clock budget for the whole measurement (warm-up included).
#[derive(Debug, Clone, Copy)]
pub struct Budget {
    pub start: Instant,
    pub limit: Duration,
}
impl Budget {
    pub fn new(secs: f64) -> Self { Budget { start: Instant::now(), limit: Duration::from_secs_f64(secs.max(0.1)) } }
    pub fn expired(&self) -> bool { self.start.elapsed() >= self.limit }
    pub fn remaining(&self) -> Duration { self.limit.saturating_sub(self.start.elapsed()) }
}

/// The measurement loop shared by every path (run, attach, daemon): polls `alive` and `steps`
/// every `tick` and returns at target exit, steady state (when `use_steady`) or budget expiry.
pub fn supervise_loop(budget: &Budget, use_steady: bool, cfg: &SteadyCfg, tick: Duration, mut alive: impl FnMut() -> bool, mut steps: impl FnMut() -> Option<Vec<u64>>) -> Stop {
    loop {
        if !alive() { return Stop::Exited; }
        if budget.expired() { return Stop::Budget; }
        if let Some(st) = steps() {
            if use_steady { if let s @ Stop::Steady { .. } = steady(&st, cfg) { return s; } }
        }
        std::thread::sleep(tick.min(budget.remaining()).max(Duration::from_millis(1)));
    }
}

/// Live step-duration extraction from a stream of kernel names with start timestamps
/// (same periodicity rule as the offline analyzer, but incremental and cheap).
#[derive(Default)]
pub struct LiveSteps {
    names: Vec<u32>,
    starts: Vec<u64>,
    ids: std::collections::HashMap<String, u32>,
    period: Option<usize>,
    pub nvtx: Vec<(String, u64, u64)>,
}
impl LiveSteps {
    pub fn push_kernel(&mut self, name: &str, start_ns: u64) {
        let n = self.ids.len() as u32;
        let id = *self.ids.entry(name.to_string()).or_insert(n);
        self.names.push(id);
        self.starts.push(start_ns);
    }
    pub fn push_nvtx(&mut self, name: &str, s: u64, e: u64) { self.nvtx.push((name.into(), s, e)); }
    /// Step durations seen so far.
    pub fn steps(&mut self) -> Vec<u64> {
        // NVTX ranges whose name repeats win
        let mut cnt: std::collections::HashMap<&str, usize> = Default::default();
        for (n, _, _) in &self.nvtx { *cnt.entry(n.as_str()).or_default() += 1; }
        if let Some((best, c)) = cnt.iter().max_by_key(|(n, c)| (n.to_ascii_lowercase().contains("step") as u8, **c)) {
            if *c >= 2 {
                let best = best.to_string();
                return self.nvtx.iter().filter(|x| x.0 == best).map(|x| x.2 - x.1).collect();
            }
        }
        let n = self.names.len().min(20_000);
        if self.period.is_none() && n >= 8 {
            let seq = &self.names[..n];
            self.period = (1..=(n / 4).min(4096)).find(|&p| (0..n - p).filter(|&i| seq[i] == seq[i + p]).count() as f64 >= 0.9 * (n - p) as f64);
        }
        match self.period {
            Some(p) => self.starts.iter().step_by(p).collect::<Vec<_>>().windows(2).map(|w| w[1] - w[0]).collect(),
            None => vec![],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn steady_stops_on_stable_steps_after_warmup() {
        let c = SteadyCfg::default();
        let mut v: Vec<u64> = vec![50_000_000, 30_000_000, 20_000_000, 12_000_000, 11_000_000]; // warm-up
        for i in 0..19 { v.push(10_000_000 + (i % 3) * 50_000); }
        eprintln!("cps {:?}", change_points(&v));
        assert_eq!(steady(&v, &c), Stop::Continue, "needs 20 steady steps");
        v.push(10_000_000);
        assert!(matches!(steady(&v, &c), Stop::Steady { steps: 25, .. }));
    }
    #[test]
    fn noisy_steps_stop_only_when_mean_is_tight() {
        let c = SteadyCfg::default();
        // CV ~13 %: 20-step window never steady; mean CI ±2 % needs ~(1.96*0.13/0.02)^2 = 163 steps
        let v: Vec<u64> = (0..120).map(|i| if i % 2 == 0 { 10_000_000 } else { 13_000_000 }).collect();
        assert_eq!(steady(&v, &c), Stop::Continue);
        let v: Vec<u64> = (0..250).map(|i| if i % 2 == 0 { 10_000_000 } else { 13_000_000 }).collect();
        assert!(matches!(steady(&v, &c), Stop::Steady { .. }));
    }
    #[test]
    fn live_steps_from_kernel_period() {
        let mut l = LiveSteps::default();
        let mut t = 0;
        for _ in 0..40 { for k in ["a", "b", "c"] { l.push_kernel(k, t); t += 1000; } t += 7000; }
        let s = l.steps();
        assert!(s.len() >= 30);
        assert!(s.iter().all(|&d| d == 10_000));
        assert!(matches!(steady(&s, &SteadyCfg::default()), Stop::Steady { .. }));
    }
    #[test]
    fn supervise_stops_on_steady_budget_or_exit() {
        let c = SteadyCfg::default();
        let tick = Duration::from_millis(5);
        // steps arrive over time and become stable -> steady stop well before the budget
        let t = Instant::now();
        let mut n = 0usize;
        let st = supervise_loop(&Budget::new(5.0), true, &c, tick, || true, || { n += 2; Some((0..n).map(|i| if i < 5 { 50_000_000 } else { 10_000_000 }).collect()) });
        assert!(matches!(st, Stop::Steady { .. }), "{st:?}");
        assert!(t.elapsed() < Duration::from_secs(2));
        // never-stable steps -> budget
        let t = Instant::now();
        let mut k = 0u64;
        let st = supervise_loop(&Budget::new(0.3), true, &c, tick, || true, || { k += 1; Some((0..k).map(|i| 1_000_000 * (1 + (i % 2) * 3)).collect()) });
        assert_eq!(st, Stop::Budget);
        assert!(t.elapsed() < Duration::from_millis(600), "{:?}", t.elapsed());
        // steady detection off -> budget even with stable steps
        let st = supervise_loop(&Budget::new(0.2), false, &c, tick, || true, || Some(vec![10_000_000; 100]));
        assert_eq!(st, Stop::Budget);
        // target exits
        let mut a = 3;
        let st = supervise_loop(&Budget::new(5.0), true, &c, tick, || { a -= 1; a > 0 }, || None);
        assert_eq!(st, Stop::Exited);
    }
    #[test]
    fn change_points_find_level_shifts_and_block_early_steady() {
        // 30 steps at 10 ms (+-0.3 %), then a 3 % shift to 10.3 ms: a 20-step window mixing both has CV < 2 %
        let mut v: Vec<u64> = (0..30).map(|i| 10_000_000 + (i % 3) * 30_000).collect();
        v.extend((0..10).map(|i| 10_300_000 + (i % 3) * 30_000));
        assert_eq!(change_points(&v), vec![30]);
        assert!(window_cv(&v, &SteadyCfg::default()).unwrap().0 < 0.02, "old rule alone would stop here");
        assert_eq!(steady(&v, &SteadyCfg::default()), Stop::Continue);
        v.extend((0..10).map(|i| 10_300_000 + (i % 3) * 30_000));
        assert!(matches!(steady(&v, &SteadyCfg::default()), Stop::Steady { .. }));
        // stationary noise and single outliers -> no change point
        let w: Vec<u64> = (0..200).map(|i| 10_000_000 + ((i * 7919) % 13) * 20_000 + if i == 77 { 5_000_000 } else { 0 }).collect();
        assert!(change_points(&w).is_empty(), "{:?}", change_points(&w));
        // warm-up decay then plateau
        let mut u: Vec<u64> = vec![40_000_000, 30_000_000, 22_000_000, 16_000_000, 13_000_000, 11_000_000];
        u.extend((0..50).map(|i| 10_000_000 + (i % 2) * 20_000));
        let cp = change_points(&u);
        assert!(!cp.is_empty() && *cp.last().unwrap() <= 10, "{cp:?}"); // plateau starts by step 6; median filter delays by <= 4
    }
    #[test]
    fn budget_expires() {
        let b = Budget::new(0.2);
        assert!(!b.expired());
        std::thread::sleep(Duration::from_millis(250));
        assert!(b.expired());
    }
}
