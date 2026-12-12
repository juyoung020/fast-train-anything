//! Overhead benchmark: how much slower does a fixed amount of target work run while profiled?
//!
//!   fta-cpu-bench [--reps N] [--hz H] [--modes base,user,etw] [--scenarios busy1,allcores,oversub,lock,python]
//!                 [--python PATH] [--out FILE.json]
//!
//! Each run spawns the fixture gated on stdin, attaches the profiler (mode != base), waits
//! 300 ms so attach cost is outside the timed region, then releases the work; the fixture
//! reports its own elapsed seconds. Modes are interleaved in rotating order within every
//! repetition (drift and thermal effects hit all modes alike). Reported per scenario × mode:
//! median, min, max work time, overhead = median / median(base) − 1, and the spread of the
//! paired per-repetition ratios (min / median / max).
use fta_cpu_prof::{BackendPref, Cfg, Target};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::Duration;

fn fixture() -> std::path::PathBuf {
    let me = std::env::current_exe().unwrap();
    me.with_file_name(if cfg!(windows) { "fta-cpu-fixture.exe" } else { "fta-cpu-fixture" })
}

fn scenario_cmd(sc: &str, py: &str) -> Vec<String> {
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let f = fixture().to_string_lossy().into_owned();
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    match sc {
        // ~1.5 s of single-thread work
        "busy1" => s(&[&f, "work", "1", "200000"]),
        // the same per-core work on every core
        "allcores" => { let mut v = s(&[&f, "work"]); v.push(cores.to_string()); v.push((200_000 * cores).to_string()); v }
        // 3× more threads than cores, same total work as allcores
        "oversub" => { let mut v = s(&[&f, "work"]); v.push((3 * cores).to_string()); v.push((200_000 * cores).to_string()); v }
        // 4 threads contending on one mutex, short sleeps
        "lock" => s(&[&f, "worklock", "4", "150000"]),
        "python" => vec![py.to_string(), concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/py_work.py").to_string(), "1800".into()],
        _ => panic!("unknown scenario {sc}"),
    }
}

struct One { secs: f64, samples: u64, backend: String }

fn run_once(sc: &str, mode: &str, hz: u32, py: &str) -> Result<One, String> {
    let cmd = scenario_cmd(sc, py);
    let mut child = Command::new(&cmd[0]).args(&cmd[1..]).env("FTA_FIXTURE_GATE", "1").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().map_err(|e| e.to_string())?;
    let pid = child.id();
    let prof = match mode {
        "base" => None,
        m => {
            // `etw+stacks=profile` style variants: env knobs of the ETW backend for overhead studies
            let (base_mode, knobs) = m.split_once('+').unwrap_or((m, ""));
            std::env::remove_var("FTA_ETW_STACKS");
            std::env::remove_var("FTA_ETW_PRIO");
            for kv in knobs.split('+').filter(|s| !s.is_empty()) {
                if let Some((k, v)) = kv.split_once('=') { std::env::set_var(format!("FTA_ETW_{}", k.to_ascii_uppercase()), v); }
            }
            let backend = if base_mode == "etw" { BackendPref::Etw } else { BackendPref::UserMode };
            Some(fta_cpu_prof::start(Cfg { target: Target::Attach(pid), hz, backend, python: sc == "python", duration: Some(Duration::from_secs(120)), ..Default::default() }))
        }
    };
    std::thread::sleep(Duration::from_millis(300));
    child.stdin.take().unwrap().write_all(b"go\n").map_err(|e| e.to_string())?;
    let mut line = String::new();
    BufReader::new(child.stdout.take().unwrap()).read_line(&mut line).map_err(|e| e.to_string())?;
    let _ = child.wait();
    let secs: f64 = line.trim().parse().map_err(|_| format!("fixture output {line:?}"))?;
    let (samples, backend) = match prof {
        None => (0, "none".to_string()),
        Some(p) => { let (rep, _) = p.join()?; (rep.samples, rep.backend.name) }
    };
    Ok(One { secs, samples, backend })
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n == 0 { return f64::NAN; }
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let reps: usize = get("--reps").and_then(|s| s.parse().ok()).unwrap_or(7);
    let hz: u32 = get("--hz").and_then(|s| s.parse().ok()).unwrap_or(1000);
    let modes: Vec<String> = get("--modes").unwrap_or_else(|| "base,user,etw".into()).split(',').map(String::from).collect();
    let scen: Vec<String> = get("--scenarios").unwrap_or_else(|| "busy1,allcores,oversub,lock,python".into()).split(',').map(String::from).collect();
    let py = get("--python").unwrap_or_else(|| "python".into());
    let out = get("--out");
    let mut res: std::collections::BTreeMap<(String, String), Vec<f64>> = Default::default();
    let mut backends: std::collections::BTreeMap<(String, String), String> = Default::default();
    let mut samples: std::collections::BTreeMap<(String, String), Vec<f64>> = Default::default();
    let mut errors = vec![];
    for r in 0..reps {
        for sc in &scen {
            for k in 0..modes.len() {
                let m = &modes[(k + r) % modes.len()];
                match run_once(sc, m, hz, &py) {
                    Ok(o) => {
                        eprintln!("rep {r} {sc:9} {m:5} {:.4} s  samples {}  ({})", o.secs, o.samples, o.backend);
                        res.entry((sc.clone(), m.clone())).or_default().push(o.secs);
                        samples.entry((sc.clone(), m.clone())).or_default().push(o.samples as f64);
                        backends.insert((sc.clone(), m.clone()), o.backend);
                    }
                    Err(e) => { eprintln!("rep {r} {sc} {m}: ERROR {e}"); errors.push(format!("{sc}/{m}: {e}")); }
                }
            }
        }
    }
    let mut rows = vec![];
    println!("{:9} {:5} {:>9} {:>9} {:>9} {:>9} {:>26} {:>9}  backend", "scenario", "mode", "median_s", "min_s", "max_s", "overhead", "paired ratio min/med/max", "samples");
    for sc in &scen {
        let base = res.get(&(sc.clone(), "base".into())).cloned();
        let bmed = base.clone().map(|mut v| median(&mut v));
        for m in &modes {
            let Some(v) = res.get(&(sc.clone(), m.clone())) else { continue };
            let mut v2 = v.clone();
            let med = median(&mut v2);
            let (mn, mx) = (v2[0], v2[v2.len() - 1]);
            let ov = bmed.map(|b| med / b - 1.0);
            let mut ratios: Vec<f64> = match &base { Some(b) => v.iter().zip(b.iter()).map(|(x, y)| x / y - 1.0).collect(), None => vec![] };
            let rmed = median(&mut ratios);
            let (rmin, rmax) = (ratios.first().copied().unwrap_or(f64::NAN), ratios.last().copied().unwrap_or(f64::NAN));
            let smed = median(&mut samples.get(&(sc.clone(), m.clone())).cloned().unwrap_or_default());
            let be = backends.get(&(sc.clone(), m.clone())).cloned().unwrap_or_default();
            println!("{sc:9} {m:5} {med:9.4} {mn:9.4} {mx:9.4} {:>8.2}% {:>8.2}%/{:>6.2}%/{:>6.2}% {smed:9.0}  {be}", ov.unwrap_or(f64::NAN) * 100.0, rmin * 100.0, rmed * 100.0, rmax * 100.0);
            rows.push(serde_json::json!({"scenario": sc, "mode": m, "backend": be, "runs": v, "median_s": med, "min_s": mn, "max_s": mx,
                "overhead_pct": ov.map(|o| o * 100.0), "paired_overhead_pct": {"min": rmin * 100.0, "median": rmed * 100.0, "max": rmax * 100.0}, "median_samples": smed}));
        }
    }
    for e in &errors { println!("error: {e}"); }
    if let Some(o) = out {
        let j = serde_json::json!({"reps": reps, "hz": hz, "cores": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0), "rows": rows, "errors": errors});
        std::fs::write(&o, serde_json::to_string_pretty(&j).unwrap()).unwrap();
    }
}
