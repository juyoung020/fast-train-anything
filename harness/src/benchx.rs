//! Measurement: timed runs with CPU time, A/A rotation rounds with an IQR noise band (paired changes),
//! `TFA_MICRO` breakdown fields, provenance (git, CPU model, threads, load, GPU name/usage at start).
//! Speed rules (same as fta-prof): one wall-clock budget bounds the whole bench (warm-up included; a run
//! still going at the deadline is killed and discarded), warm-up runs are discarded, and measuring stops at
//! steady state: CV < 2 % over the last >= 20 iterations, or 95 % CI half-width of the mean <= 2 % after >= 100.
use crate::util::*;
use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;
use std::process::Stdio;
use std::time::Instant;

pub struct Run {
    pub wall: f64,
    pub cpu: Option<f64>,
    pub out: String,
    pub ok: bool,
    /// killed at the budget deadline (result unusable)
    pub timed_out: bool,
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    pub struct Ft {
        lo: u32,
        hi: u32,
    }
    impl Ft {
        pub fn secs(self) -> f64 {
            ((self.hi as u64) << 32 | self.lo as u64) as f64 * 1e-7
        }
    }
    extern "system" {
        fn GetProcessTimes(h: *mut c_void, c: *mut Ft, e: *mut Ft, k: *mut Ft, u: *mut Ft) -> i32;
        fn GetSystemTimes(idle: *mut Ft, kernel: *mut Ft, user: *mut Ft) -> i32;
    }
    pub fn child_cpu(child: &std::process::Child) -> Option<f64> {
        use std::os::windows::io::AsRawHandle;
        let (mut c, mut e, mut k, mut u) = (Ft::default(), Ft::default(), Ft::default(), Ft::default());
        // SAFETY: the handle belongs to a live (waited, not yet dropped) Child; out-params are valid stack values.
        let ok = unsafe { GetProcessTimes(child.as_raw_handle() as *mut c_void, &mut c, &mut e, &mut k, &mut u) };
        (ok != 0).then(|| k.secs() + u.secs())
    }
    /// Whole-machine CPU busy fraction over a short window (Windows has no load average).
    pub fn cpu_busy(ms: u64) -> Option<f64> {
        let snap = || {
            let (mut i, mut k, mut u) = (Ft::default(), Ft::default(), Ft::default());
            // SAFETY: valid out-params.
            let ok = unsafe { GetSystemTimes(&mut i, &mut k, &mut u) };
            (ok != 0).then(|| (i.secs(), k.secs() + u.secs()))
        };
        let (i0, t0) = snap()?;
        std::thread::sleep(std::time::Duration::from_millis(ms));
        let (i1, t1) = snap()?;
        let total = t1 - t0;
        (total > 0.0).then(|| 1.0 - (i1 - i0) / total)
    }
}

#[cfg(unix)]
mod sys {
    extern "C" {
        fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
    }
    pub fn children_cpu() -> Option<f64> {
        let mut r = [0i64; 18];
        // SAFETY: rusage is at most 144 bytes on 64-bit Linux/macOS; the buffer is 144 bytes.
        let ok = unsafe { getrusage(-1, &mut r) };
        (ok == 0).then(|| r[0] as f64 + (r[1] & 0xffff_ffff) as f64 * 1e-6 + r[2] as f64 + (r[3] & 0xffff_ffff) as f64 * 1e-6)
    }
}

pub fn run_timed(cmd: &[String], dir: &Path) -> Res<Run> {
    run_timed_pad(cmd, dir, 0, None)
}

/// Kill a process and its children (used at the budget deadline and by `tfa job stop`).
pub fn kill_tree(pid: u32) {
    #[cfg(windows)]
    let _ = std::process::Command::new("taskkill").args(["/PID", &pid.to_string(), "/T", "/F"]).stdout(Stdio::null()).stderr(Stdio::null()).status();
    #[cfg(not(windows))]
    {
        let _ = std::process::Command::new("pkill").args(["-KILL", "-P", &pid.to_string()]).stdout(Stdio::null()).stderr(Stdio::null()).status();
        let _ = std::process::Command::new("kill").args(["-KILL", &pid.to_string()]).stdout(Stdio::null()).stderr(Stdio::null()).status();
    }
}

/// `pad` bytes of env padding (TFA_PAD) shift the child's stack/env layout so layout bias averages out.
/// With a `deadline`, a watchdog thread kills the run when it is reached (`timed_out`); timing is unaffected
/// because the main thread still blocks in `wait()`.
pub fn run_timed_pad(cmd: &[String], dir: &Path, pad: usize, deadline: Option<Instant>) -> Res<Run> {
    if cmd.is_empty() {
        return err("empty command");
    }
    #[cfg(unix)]
    let c0 = sys::children_cpu();
    let t0 = Instant::now();
    let mut child = std::process::Command::new(resolve_prog(&cmd[0]))
        .args(&cmd[1..])
        .current_dir(dir)
        .env("TFA_PAD", "x".repeat(pad))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{}: {e}", cmd[0]))?;
    let mut so = child.stdout.take().unwrap();
    let mut se = child.stderr.take().unwrap();
    let t1 = std::thread::spawn(move || {
        let mut s = vec![];
        let _ = so.read_to_end(&mut s);
        s
    });
    let t2 = std::thread::spawn(move || {
        let mut s = vec![];
        let _ = se.read_to_end(&mut s);
        s
    });
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let killed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let dog = deadline.map(|d| {
        let pid = child.id();
        let killed = killed.clone();
        std::thread::spawn(move || {
            if let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = done_rx.recv_timeout(d.saturating_duration_since(Instant::now())) {
                killed.store(true, std::sync::atomic::Ordering::SeqCst);
                kill_tree(pid);
            }
        })
    });
    let status = child.wait().map_err(|e| e.to_string())?;
    let wall = t0.elapsed().as_secs_f64();
    let _ = done_tx.send(());
    if let Some(h) = dog {
        let _ = h.join();
    }
    let timed_out = killed.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(windows)]
    let cpu = sys::child_cpu(&child);
    #[cfg(unix)]
    let cpu = match (c0, sys::children_cpu()) {
        (Some(a), Some(b)) => Some(b - a),
        _ => None,
    };
    #[cfg(not(any(windows, unix)))]
    let cpu = None;
    let out = format!("{}\n{}", String::from_utf8_lossy(&t1.join().unwrap_or_default()), String::from_utf8_lossy(&t2.join().unwrap_or_default()));
    Ok(Run { wall, cpu, out, ok: status.success() && !timed_out, timed_out })
}

/// Last occurrence of `<prefix><number>` in the output.
pub fn parse_metric(out: &str, prefix: &str) -> Option<f64> {
    let mut found = None;
    for line in out.lines() {
        let mut rest = line;
        while let Some(i) = rest.find(prefix) {
            rest = &rest[i + prefix.len()..];
            let num: String = rest.trim_start().chars().take_while(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '-' | '+')).collect();
            if let Ok(v) = num.parse::<f64>() {
                found = Some(v);
            }
        }
    }
    found
}

/// Sum of every `TFA_MICRO k=v ...` line per field.
pub fn parse_micro(out: &str) -> BTreeMap<String, f64> {
    let mut m = BTreeMap::new();
    for line in out.lines() {
        if let Some(rest) = line.trim().strip_prefix("TFA_MICRO") {
            for kv in rest.split_whitespace() {
                if let Some((k, v)) = kv.split_once('=') {
                    if let Ok(x) = v.parse::<f64>() {
                        *m.entry(k.to_string()).or_insert(0.0) += x;
                    }
                }
            }
        }
    }
    m
}

/// Measurement-trap detector for one run's micro fields (all in ms) vs its wall time.
pub fn micro_warnings(micro: &BTreeMap<String, f64>, wall_s: f64) -> Vec<String> {
    let mut w = vec![];
    let gpu_keys = ["kernel_ms", "launch_ms", "h2d_ms", "d2h_ms"];
    if gpu_keys.iter().any(|k| micro.contains_key(*k)) && !micro.contains_key("sync_ms") {
        w.push("GPU timing fields without sync_ms: CUDA is asynchronous — time with events and synchronize before reading, or the numbers measure launch only".into());
    }
    let total: f64 = micro.iter().filter(|(k, _)| k.ends_with("_ms")).map(|(_, v)| v).sum();
    if wall_s > 0.0 && total > wall_s * 1000.0 * 1.05 {
        w.push(format!("micro fields sum to {total:.1} ms but the run took {:.1} ms wall: double counting or wrong units", wall_s * 1000.0));
    }
    w
}

/// Python `statistics.quantiles(n=4)` (exclusive method) → (q1, median, q3).
pub fn quartiles(xs: &[f64]) -> (f64, f64, f64) {
    let mut s: Vec<f64> = xs.iter().copied().filter(|x| x.is_finite()).collect();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n == 0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if n == 1 {
        return (s[0], s[0], s[0]);
    }
    let q = |p: f64| {
        let m = (n as f64 + 1.0) * p;
        let j = (m.floor() as usize).clamp(1, n - 1);
        let d = m - j as f64;
        s[j - 1] + d * (s[j] - s[j - 1])
    };
    (q(0.25), q(0.5), q(0.75))
}

/// Tukey fences: indices of mild (1.5 IQR) and severe (3 IQR) outliers. Reported, never dropped.
pub fn tukey(xs: &[f64]) -> (Vec<usize>, Vec<usize>) {
    let (q1, _, q3) = quartiles(xs);
    let iqr = q3 - q1;
    let mut mild = vec![];
    let mut severe = vec![];
    for (i, &x) in xs.iter().enumerate() {
        if x < q1 - 3.0 * iqr || x > q3 + 3.0 * iqr {
            severe.push(i)
        } else if x < q1 - 1.5 * iqr || x > q3 + 1.5 * iqr {
            mild.push(i)
        }
    }
    (mild, severe)
}

/// Bootstrap test on the ratio of medians (b/a - 1). Returns (verdict, ci_low_pct, ci_high_pct).
/// improved/regressed only if the 95% CI lies entirely beyond +-noise_pct; lower is better.
pub fn bootstrap_change(a: &[f64], b: &[f64], noise_pct: f64, iters: usize, seed: u64) -> (&'static str, f64, f64) {
    if a.len() < 3 || b.len() < 3 {
        return ("inconclusive", f64::NAN, f64::NAN);
    }
    let mut rng = Rng(seed);
    let mut ch = Vec::with_capacity(iters);
    for _ in 0..iters {
        let ra: Vec<f64> = (0..a.len()).map(|_| a[rng.below(a.len())]).collect();
        let rb: Vec<f64> = (0..b.len()).map(|_| b[rng.below(b.len())]).collect();
        ch.push((quartiles(&rb).1 / quartiles(&ra).1 - 1.0) * 100.0);
    }
    ch.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let lo = ch[(iters as f64 * 0.025) as usize];
    let hi = ch[((iters as f64 * 0.975) as usize).min(iters - 1)];
    let v = if hi < -noise_pct {
        "improved"
    } else if lo > noise_pct {
        "regressed"
    } else if lo >= -noise_pct && hi <= noise_pct {
        "no-change"
    } else {
        "inconclusive"
    };
    (v, lo, hi)
}

/// Harness overhead: median wall time of an empty command, subtracted from reported times.
pub fn calibrate_overhead(dir: &Path, n: usize) -> f64 {
    let empty: Vec<String> = if cfg!(windows) { vec!["cmd".into(), "/C".into(), "exit".into(), "0".into()] } else { vec!["true".into()] };
    let xs: Vec<f64> = (0..n).filter_map(|_| run_timed(&empty, dir).ok().map(|r| r.wall)).collect();
    if xs.is_empty() { 0.0 } else { quartiles(&xs).1 }
}

pub fn stats(xs: &[f64]) -> J {
    if xs.is_empty() {
        return J::Null;
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    let (q1, med, q3) = quartiles(xs);
    let mn = xs.iter().cloned().fold(f64::INFINITY, f64::min);
    let mx = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    json!({"n": xs.len(), "min": mn, "max": mx, "median": med, "q1": q1, "q3": q3, "mean": mean,
           "rel_stdev": if mean != 0.0 { var.sqrt() / mean.abs() } else { 0.0 }, "values": xs})
}

/// Verdict from paired % changes (candidate vs baseline) and A/A % changes (baseline vs baseline).
/// For times, negative change = faster. Only outside the A/A IQR band counts.
pub fn aa_verdict(cand_change: &[f64], aa_change: &[f64], lower_is_better: bool) -> (&'static str, J) {
    let (cq1, cm, cq3) = quartiles(cand_change);
    let (aq1, am, aq3) = quartiles(aa_change);
    let (aq1, aq3) = (aq1.min(0.0), aq3.max(0.0)); // the band always contains 0
    let verdict = if cand_change.len() < 3 {
        "inconclusive"
    } else if lower_is_better {
        if cq3 < aq1 {
            "faster"
        } else if cq1 > aq3 {
            "slower"
        } else {
            "noise"
        }
    } else if cq1 > aq3 {
        "faster"
    } else if cq3 < aq1 {
        "slower"
    } else {
        "noise"
    };
    (verdict, json!({"cand": {"q1": cq1, "median": cm, "q3": cq3}, "aa": {"q1": aq1, "median": am, "q3": aq3}}))
}

pub fn provenance(dir: &Path) -> J {
    let cap = |cmd: &str, args: &[&str]| -> Option<String> {
        let o = std::process::Command::new(cmd).args(args).current_dir(dir).output().ok()?;
        o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    let cpu_model = std::env::var("PROCESSOR_IDENTIFIER").ok().or_else(|| {
        std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|s| s.lines().find(|l| l.starts_with("model name")).map(|l| l.split(':').nth(1).unwrap_or("").trim().to_string()))
    });
    #[cfg(windows)]
    let load = json!({"cpu_busy_fraction_250ms": sys::cpu_busy(250)});
    #[cfg(not(windows))]
    let load = json!({"loadavg": std::fs::read_to_string("/proc/loadavg").ok().map(|s| s.split_whitespace().take(3).collect::<Vec<_>>().join(" "))});
    json!({
        "git_rev": cap("git", &["rev-parse", "HEAD"]),
        "git_dirty": cap("git", &["status", "--porcelain"]).map(|s| !s.is_empty()),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "cpu_model": cpu_model,
        "logical_threads": std::thread::available_parallelism().map(|n| n.get()).ok(),
        "load_at_start": load,
        // query only (no CUDA context is created): shows whether another job holds the GPU
        "gpu": cap("nvidia-smi", &["--query-gpu=name,driver_version,memory.total,clocks.sm,power.draw,clocks_throttle_reasons.active", "--format=csv,noheader"]),
        "gpu_busy_at_start": cap("nvidia-smi", &["--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"]),
        "tfa_version": env!("CARGO_PKG_VERSION"),
    })
}

/// Measurement-time control shared by every bench mode.
#[derive(Clone, Debug)]
pub struct Speed {
    /// wall-clock seconds for the whole bench, warm-up and calibration included
    pub budget_s: f64,
    /// fixed number of timed iterations/rounds (still bounded by the budget); None = auto stop
    pub fixed: Option<usize>,
    /// auto stop at steady state (ignored when `fixed` is set)
    pub steady: bool,
    /// CV threshold over the last `STEADY_WINDOW` iterations
    pub cv: f64,
}
impl Default for Speed {
    fn default() -> Self {
        Speed { budget_s: 60.0, fixed: None, steady: true, cv: 0.02 }
    }
}
pub const STEADY_WINDOW: usize = 20;
pub const CI_MIN_N: usize = 100;
pub const CI_HALF_WIDTH: f64 = 0.02;
/// Hard cap on auto iterations (a trivially fast command could otherwise spin the whole budget).
pub const AUTO_MAX: usize = 10_000;

/// Steady state of post-warm-up values: CV < `cv` over the last 20, or 95 % CI half-width of the mean
/// <= 2 % after >= 100. Returns a human-readable reason.
pub fn steady_reason(xs: &[f64], cv: f64) -> Option<String> {
    let msd = |w: &[f64]| {
        let n = w.len() as f64;
        let m = w.iter().sum::<f64>() / n;
        (m, (w.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt())
    };
    if xs.len() < STEADY_WINDOW {
        return None;
    }
    let (m, sd) = msd(&xs[xs.len() - STEADY_WINDOW..]);
    if m > 0.0 && sd / m < cv {
        return Some(format!("steady: CV {:.2}% < {:.1}% over the last {STEADY_WINDOW} of {}", sd / m * 100.0, cv * 100.0, xs.len()));
    }
    if xs.len() >= CI_MIN_N {
        let (m, sd) = msd(xs);
        let hw = 1.96 * sd / (xs.len() as f64).sqrt() / m;
        if m > 0.0 && hw <= CI_HALF_WIDTH {
            return Some(format!("steady: 95% CI half-width {:.2}% <= {:.0}% after {}", hw * 100.0, CI_HALF_WIDTH * 100.0, xs.len()));
        }
    }
    None
}

pub struct AbOpts {
    pub baseline: Vec<String>,
    pub candidate: Vec<String>,
    pub warmup: usize,
    pub metric_prefix: Option<String>,
    pub higher_is_better: bool,
    pub micro: bool,
    pub speed: Speed,
}

/// A/A rotation: each round runs [baseline, baseline(A/A), candidate] rotated left by round%3,
/// so drift (thermal, caches, other jobs) hits every side equally. Warm-up once per side first (discarded).
/// Rounds continue until every side is steady (on the judged values), the fixed round count, or the budget.
pub fn ab_bench(dir: &Path, o: &AbOpts) -> Res<J> {
    let t_start = Instant::now();
    let deadline = t_start + std::time::Duration::from_secs_f64(o.speed.budget_s.max(0.1));
    let sides = [&o.baseline, &o.baseline, &o.candidate];
    for _ in 0..o.warmup {
        for s in [&o.baseline, &o.candidate] {
            let r = run_timed_pad(s, dir, 0, Some(deadline))?;
            if r.timed_out {
                return err(format!("budget {}s ran out during warm-up of `{}` — raise --budget", o.speed.budget_s, s.join(" ")));
            }
            if !r.ok {
                return err(format!("warm-up of `{}` failed:\n{}", s.join(" "), clip(&r.out, 1500)));
            }
        }
    }
    let warmup_s = t_start.elapsed().as_secs_f64();
    let mut wall = [vec![], vec![], vec![]];
    let mut cpu = [vec![], vec![], vec![]];
    let mut metric = [vec![], vec![], vec![]];
    let mut micro: [Vec<BTreeMap<String, f64>>; 3] = [vec![], vec![], vec![]];
    let mut warnings = vec![];
    let overhead = calibrate_overhead(dir, 5);
    let mut rng = Rng(now());
    let t_measure = Instant::now();
    let mut rounds_done = 0;
    let max_rounds = o.speed.fixed.unwrap_or(AUTO_MAX).max(1);
    let mut stop = format!("round limit {max_rounds}");
    'rounds: for round in 0..max_rounds {
        if Instant::now() >= deadline {
            stop = format!("budget {}s", o.speed.budget_s);
            break;
        }
        let mut order = [0usize, 1, 2];
        order.rotate_left(round % 3);
        let lens = (wall.each_ref().map(|v| v.len()), cpu.each_ref().map(|v| v.len()), metric.each_ref().map(|v| v.len()), micro.each_ref().map(|v| v.len()));
        for &side in &order {
            let r = run_timed_pad(sides[side], dir, rng.below(4096), Some(deadline))?;
            if r.timed_out {
                // drop the partial round so the sides stay paired
                for i in 0..3 {
                    wall[i].truncate(lens.0[i]);
                    cpu[i].truncate(lens.1[i]);
                    metric[i].truncate(lens.2[i]);
                    micro[i].truncate(lens.3[i]);
                }
                stop = format!("budget {}s (run killed at the deadline, partial round discarded)", o.speed.budget_s);
                break 'rounds;
            }
            if !r.ok {
                return err(format!("round {round}: `{}` failed:\n{}", sides[side].join(" "), clip(&r.out, 1500)));
            }
            eprintln!("round {round} {}: {:.3}s", ["baseline", "baseline(A/A)", "candidate"][side], r.wall);
            wall[side].push((r.wall - overhead).max(0.0));
            if let Some(c) = r.cpu {
                cpu[side].push(c);
            }
            if let Some(p) = &o.metric_prefix {
                match parse_metric(&r.out, p) {
                    Some(m) => metric[side].push(m),
                    None => warnings.push(format!("round {round}: metric `{p}` not found in output")),
                }
            }
            if o.micro {
                let m = parse_micro(&r.out);
                for w in micro_warnings(&m, r.wall) {
                    if !warnings.contains(&w) {
                        warnings.push(w);
                    }
                }
                micro[side].push(m);
            }
        }
        rounds_done += 1;
        if o.speed.fixed.is_none() && o.speed.steady {
            let judged = if o.metric_prefix.is_some() && metric.iter().all(|m| m.len() == rounds_done) { &metric } else { &wall };
            let rs: Vec<Option<String>> = judged.iter().map(|v| steady_reason(v, o.speed.cv)).collect();
            if rs.iter().all(|r| r.is_some()) {
                stop = format!("{} (every side)", rs[2].clone().unwrap());
                break;
            }
        }
    }
    if o.speed.fixed.is_some_and(|f| rounds_done < f) || (o.speed.fixed.is_none() && stop.starts_with("budget") && rounds_done < STEADY_WINDOW) {
        warnings.push(format!("{stop} reached after {rounds_done} rounds — not steady; raise --budget for a firmer verdict"));
    }
    let measure_s = t_measure.elapsed().as_secs_f64();
    let use_metric = o.metric_prefix.is_some() && metric.iter().all(|m| m.len() == wall[0].len());
    let (vals, lower_better) = if use_metric { (&metric, !o.higher_is_better) } else { (&wall, true) };
    let pct = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(x, y)| (y - x) / x * 100.0).collect() };
    let cand = pct(&vals[0], &vals[2]);
    let aa = pct(&vals[0], &vals[1]);
    let (verdict, q) = aa_verdict(&cand, &aa, lower_better);
    let med = |v: &[f64]| quartiles(v).1;
    let speedup = if use_metric {
        if o.higher_is_better {
            med(&vals[2]) / med(&vals[0])
        } else {
            med(&vals[0]) / med(&vals[2])
        }
    } else {
        med(&wall[0]) / med(&wall[2])
    };
    let mut micro_med = json!({});
    if o.micro {
        for (side, name) in [(0, "baseline"), (2, "candidate")] {
            let mut keys: Vec<String> = micro[side].iter().flat_map(|m| m.keys().cloned()).collect();
            keys.sort();
            keys.dedup();
            let mut f = serde_json::Map::new();
            for k in keys {
                let xs: Vec<f64> = micro[side].iter().filter_map(|m| m.get(&k).copied()).collect();
                f.insert(k, json!(med(&xs)));
            }
            micro_med[name] = J::Object(f);
        }
    }
    for (i, n) in ["baseline", "baseline(A/A)", "candidate"].iter().enumerate() {
        let (mn, mx) = (wall[i].iter().cloned().fold(f64::INFINITY, f64::min), wall[i].iter().cloned().fold(0.0, f64::max));
        if mn > 0.0 && mx / mn > 10.0 {
            warnings.push(format!("{n}: max/min > 10x — compilation/caching inside the timed runs? add warm-up"));
        }
    }
    let mut outliers = json!({});
    for (i, n) in ["baseline", "baseline_aa", "candidate"].iter().enumerate() {
        let (mild, severe) = tukey(&wall[i]);
        if severe.contains(&0) || mild.contains(&0) {
            warnings.push(format!("{n}: first timed run is an outlier — warm-up too short?"));
        }
        outliers[*n] = json!({"mild": mild, "severe": severe});
    }
    let (bv, blo, bhi) = bootstrap_change(&wall[0], &wall[2], 1.0, 2000, 7);
    Ok(json!({
        "mode": "aa-rotation",
        "rounds_done": rounds_done, "harness_overhead_s": overhead,
        "measurement": {"budget_s": o.speed.budget_s, "total_s": t_start.elapsed().as_secs_f64(), "warmup_s": warmup_s, "measure_s": measure_s,
            "warmup_discarded_per_side": o.warmup, "stop": stop, "fixed_rounds": o.speed.fixed, "steady_rule": {"cv_lt": o.speed.cv, "window": STEADY_WINDOW, "ci95_half_width_le": CI_HALF_WIDTH, "ci_min_n": CI_MIN_N}},
        "tukey_outliers": outliers,
        "bootstrap": {"verdict": bv, "ci95_change_pct": [blo, bhi], "noise_threshold_pct": 1.0},
        "judged_on": if use_metric { format!("metric `{}` ({} is better)", o.metric_prefix.clone().unwrap_or_default(), if o.higher_is_better {"higher"} else {"lower"}) } else { "wall time".into() },
        "warmup_per_side": o.warmup,
        "verdict": verdict,
        "speedup": speedup,
        "paired_change_pct": q["cand"], "aa_band_pct": q["aa"],
        "wall_seconds": {"baseline": stats(&wall[0]), "baseline_aa": stats(&wall[1]), "candidate": stats(&wall[2])},
        "cpu_seconds": {"baseline": stats(&cpu[0]), "candidate": stats(&cpu[2])},
        "metric": if use_metric { json!({"baseline": stats(&metric[0]), "candidate": stats(&metric[2])}) } else { J::Null },
        "micro_median_ms": if o.micro { micro_med } else { J::Null },
        "warnings": warnings,
        "baseline_cmd": o.baseline, "candidate_cmd": o.candidate,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tukey_and_bootstrap() {
        let (m, s) = tukey(&[10.0, 1.0, 1.01, 0.99, 1.0, 1.02, 0.98]);
        assert!(s.contains(&0) || m.contains(&0));
        let a = [1.0, 1.001, 0.999, 1.0, 1.002, 0.998, 1.0];
        let b: Vec<f64> = a.iter().map(|x| x * 0.8).collect();
        assert_eq!(bootstrap_change(&a, &b, 1.0, 1000, 1).0, "improved");
        assert_eq!(bootstrap_change(&a, &a, 1.0, 1000, 1).0, "no-change");
    }
    #[test]
    fn steady_rules() {
        // warm-up excluded by the caller; 19 values never steady, 20 tight values are
        let tight: Vec<f64> = (0..20).map(|i| 1.0 + (i % 3) as f64 * 0.005).collect();
        assert!(steady_reason(&tight[..19], 0.02).is_none());
        assert!(steady_reason(&tight, 0.02).unwrap().contains("CV"));
        // CV ~13 %: never window-steady; CI rule needs ~163 values
        let noisy = |n: usize| (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 1.3 }).collect::<Vec<f64>>();
        assert!(steady_reason(&noisy(120), 0.02).is_none());
        assert!(steady_reason(&noisy(250), 0.02).unwrap().contains("CI"));
    }
    #[test]
    fn deadline_kills_a_long_run() {
        let dir = std::env::temp_dir();
        let cmd: Vec<String> = if cfg!(windows) { ["powershell", "-NoProfile", "-Command", "Start-Sleep 20"].map(String::from).to_vec() } else { ["sleep", "20"].map(String::from).to_vec() };
        let t = Instant::now();
        let r = run_timed_pad(&cmd, &dir, 0, Some(Instant::now() + std::time::Duration::from_millis(800))).unwrap();
        assert!(r.timed_out && !r.ok);
        assert!(t.elapsed().as_secs_f64() < 10.0, "{:?}", t.elapsed());
    }
    #[test]
    fn quartiles_match_python() {
        // statistics.quantiles([1,2,3,4,5,6,7,8], n=4) == [2.25, 4.5, 6.75]
        let (a, b, c) = quartiles(&[1., 2., 3., 4., 5., 6., 7., 8.]);
        assert!((a - 2.25).abs() < 1e-12 && (b - 4.5).abs() < 1e-12 && (c - 6.75).abs() < 1e-12);
    }
    #[test]
    fn verdict_needs_to_leave_band() {
        let aa = [-3.0, 2.0, -1.0, 3.0, 1.0];
        assert_eq!(aa_verdict(&[-20.0, -22.0, -19.0, -21.0, -20.5], &aa, true).0, "faster");
        assert_eq!(aa_verdict(&[-2.0, 1.0, -1.5, 0.5, -0.5], &aa, true).0, "noise");
        assert_eq!(aa_verdict(&[15.0, 16.0, 14.0, 17.0, 15.5], &aa, true).0, "slower");
        assert_eq!(aa_verdict(&[-20.0, -21.0], &aa, true).0, "inconclusive");
        // metric higher-is-better
        assert_eq!(aa_verdict(&[20.0, 22.0, 19.0, 21.0], &aa, false).0, "faster");
    }
    #[test]
    fn micro_parse_and_traps() {
        let m = parse_micro("x\nTFA_MICRO kernel_ms=1.5 launch_ms=0.25\nTFA_MICRO kernel_ms=0.5\n");
        assert_eq!(m["kernel_ms"], 2.0);
        assert!(micro_warnings(&m, 1.0).iter().any(|w| w.contains("sync_ms")));
        let mut ok = m.clone();
        ok.insert("sync_ms".into(), 0.1);
        assert!(micro_warnings(&ok, 1.0).is_empty());
        assert!(micro_warnings(&ok, 0.001).iter().any(|w| w.contains("double counting")));
    }
}
