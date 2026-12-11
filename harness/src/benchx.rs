//! Measurement: timed runs with CPU time, A/A rotation rounds with an IQR noise band (paired changes),
//! `TFA_MICRO` breakdown fields, provenance (git, CPU model, threads, load, GPU name/usage at start).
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
    if cmd.is_empty() {
        return err("empty command");
    }
    #[cfg(unix)]
    let c0 = sys::children_cpu();
    let t0 = Instant::now();
    let mut child = std::process::Command::new(resolve_prog(&cmd[0]))
        .args(&cmd[1..])
        .current_dir(dir)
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
    let status = child.wait().map_err(|e| e.to_string())?;
    let wall = t0.elapsed().as_secs_f64();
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
    Ok(Run { wall, cpu, out, ok: status.success() })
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
        "gpu": cap("nvidia-smi", &["--query-gpu=name,driver_version,memory.total,clocks.sm,power.draw", "--format=csv,noheader"]),
        "gpu_busy_at_start": cap("nvidia-smi", &["--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"]),
        "tfa_version": env!("CARGO_PKG_VERSION"),
    })
}

pub struct AbOpts {
    pub baseline: Vec<String>,
    pub candidate: Vec<String>,
    pub rounds: usize,
    pub warmup: usize,
    pub metric_prefix: Option<String>,
    pub higher_is_better: bool,
    pub micro: bool,
}

/// A/A rotation: each round runs [baseline, baseline(A/A), candidate] rotated left by round%3,
/// so drift (thermal, caches, other jobs) hits every side equally. Warm-up once per side first.
pub fn ab_bench(dir: &Path, o: &AbOpts) -> Res<J> {
    let sides = [&o.baseline, &o.baseline, &o.candidate];
    for _ in 0..o.warmup {
        for s in [&o.baseline, &o.candidate] {
            let r = run_timed(s, dir)?;
            if !r.ok {
                return err(format!("warm-up of `{}` failed:\n{}", s.join(" "), clip(&r.out, 1500)));
            }
        }
    }
    let mut wall = [vec![], vec![], vec![]];
    let mut cpu = [vec![], vec![], vec![]];
    let mut metric = [vec![], vec![], vec![]];
    let mut micro: [Vec<BTreeMap<String, f64>>; 3] = [vec![], vec![], vec![]];
    let mut warnings = vec![];
    for round in 0..o.rounds.max(1) {
        let mut order = [0usize, 1, 2];
        order.rotate_left(round % 3);
        for &side in &order {
            let r = run_timed(sides[side], dir)?;
            if !r.ok {
                return err(format!("round {round}: `{}` failed:\n{}", sides[side].join(" "), clip(&r.out, 1500)));
            }
            eprintln!("round {round} {}: {:.3}s", ["baseline", "baseline(A/A)", "candidate"][side], r.wall);
            wall[side].push(r.wall);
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
    }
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
    Ok(json!({
        "mode": "aa-rotation",
        "judged_on": if use_metric { format!("metric `{}` ({} is better)", o.metric_prefix.clone().unwrap_or_default(), if o.higher_is_better {"higher"} else {"lower"}) } else { "wall time".into() },
        "rounds": o.rounds, "warmup_per_side": o.warmup,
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
