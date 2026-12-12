//! End-to-end: profile real fixture processes and check the profiler finds what they do.
use fta_cpu_prof::{Cfg, CpuReport, Target};
use std::time::{Duration, Instant};

const FIX: &str = env!("CARGO_BIN_EXE_fta-cpu-fixture");

/// Fixture runs measure scheduling and sampling rates: run them one at a time (the oversub
/// fixture alone saturates every core).
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> { SERIAL.lock().unwrap_or_else(|e| e.into_inner()) }

fn run(args: &[&str]) -> CpuReport {
    let mut cmd = vec![FIX.to_string()];
    cmd.extend(args.iter().map(|s| s.to_string()));
    let cfg = Cfg { target: Target::Spawn(cmd), hz: 1000, ..Default::default() };
    let (rep, samples) = fta_cpu_prof::profile(&cfg).expect("profile");
    assert!(!samples.is_empty());
    rep
}

fn thread<'a>(r: &'a CpuReport, name: &str) -> &'a fta_cpu_prof::ThreadBreakdown {
    r.threads.iter().filter(|t| t.name.contains(name) || (name == "main" && t.name.contains("fta-cpu-fixture"))).max_by_key(|t| t.samples).unwrap_or_else(|| panic!("thread {name} not found: {:?}", r.threads.iter().map(|t| &t.name).collect::<Vec<_>>()))
}

#[test]
fn busy_loop_hot_function() {
    let _serial = serial();
    let r = run(&["busy", "1.5"]);
    eprintln!("hz {:.0} sampler {:.0}us/tick hot {:?}", r.hz_achieved, r.sampler_ns_per_tick / 1e3, &r.hot_functions[..r.hot_functions.len().min(4)]);
    assert!(r.hz_achieved > 500.0, "sampling rate {}", r.hz_achieved);
    let total: u64 = r.folded_cpu.iter().map(|x| x.1).sum();
    let in_hot: u64 = r.folded_cpu.iter().filter(|(k, _)| k.contains("hot_busy_loop")).map(|x| x.1).sum();
    assert!(in_hot as f64 > 0.8 * total as f64, "hot_busy_loop in {in_hot}/{total} cpu samples");
    assert!(*r.category_totals.get("native").unwrap_or(&0) > 0);
}

#[test]
fn lock_contention_found() {
    let _serial = serial();
    let r = run(&["lock", "1.5"]);
    let lock: u64 = r.threads.iter().filter(|t| t.name.starts_with("locker")).map(|t| *t.waiting.get("lock").unwrap_or(&0)).sum();
    let all: u64 = r.threads.iter().filter(|t| t.name.starts_with("locker")).map(|t| t.samples).sum();
    eprintln!("locker lock-wait {lock}/{all}; findings {:?}", r.findings().iter().map(|f| &f.id).collect::<Vec<_>>());
    assert!(lock as f64 > 0.3 * all as f64, "lock waits {lock}/{all}");
    let f = r.findings();
    let lc = f.iter().find(|f| f.id == "lock-contention").expect("lock-contention finding");
    assert!(lc.where_.contains("contended_worker") || lc.where_.contains("lock"), "{}", lc.where_);
}

#[test]
fn sleeping_thread_is_sleep_wait() {
    let _serial = serial();
    let r = run(&["mixed", "1.5"]);
    let s = thread(&r, "sleeper");
    let sleep = *s.waiting.get("sleep").unwrap_or(&0);
    eprintln!("sleeper {:?}", s);
    assert!(sleep as f64 > 0.8 * s.samples as f64, "sleeper sleep {sleep}/{}", s.samples);
    let b = thread(&r, "busy");
    assert!(b.running as f64 > 0.8 * b.samples as f64, "busy running {}/{}", b.running, b.samples);
}

#[test]
fn oversubscription_detected() {
    let _serial = serial();
    let r = run(&["oversub", "2.0"]);
    eprintln!("runnable mean {:.1} max {} cores {} oversub {}/{} obs, ticks {}", r.mean_runnable, r.max_runnable, r.cores, r.oversubscribed_ticks, r.runnable_observations, r.ticks);
    assert!(r.max_runnable > r.cores, "max runnable {} cores {}", r.max_runnable, r.cores);
    assert!(r.findings().iter().any(|f| f.id == "cpu-oversubscription"));
}

#[test]
fn attach_and_stop_returns_fast() {
    let _serial = serial();
    let mut child = std::process::Command::new(FIX).args(["busy", "10"]).spawn().unwrap();
    std::thread::sleep(Duration::from_millis(200));
    let running = fta_cpu_prof::start(Cfg { target: Target::Attach(child.id()), duration: Some(Duration::from_secs(30)), ..Default::default() });
    std::thread::sleep(Duration::from_millis(700));
    let t = Instant::now();
    let (rep, samples) = running.stop().expect("stop");
    let stop_ms = t.elapsed().as_millis();
    let _ = child.kill();
    let _ = child.wait();
    eprintln!("stop→results {stop_ms} ms, {} samples, wall {:.2}s", samples.len(), rep.wall_ns as f64 / 1e9);
    assert!(stop_ms < 2000, "stop took {stop_ms} ms");
    assert!(rep.wall_ns < 3_000_000_000);
    assert!(rep.folded_cpu.iter().any(|(k, _)| k.contains("hot_busy_loop")));
}

#[test]
fn attach_with_budget_and_session_contract() {
    let _serial = serial();
    let mut child = std::process::Command::new(FIX).args(["mixed", "10"]).spawn().unwrap();
    std::thread::sleep(Duration::from_millis(200));
    let mut sess = fta_prof_model::Session::default();
    let t = Instant::now();
    let rep = fta_cpu_prof::collect(&Cfg { target: Target::Attach(child.id()), duration: Some(Duration::from_millis(800)), ..Default::default() }, &mut sess).unwrap();
    let el = t.elapsed();
    let _ = child.kill();
    let _ = child.wait();
    assert!(el < Duration::from_secs(3), "budget run took {el:?}");
    assert_eq!(sess.cpu.len() as u64, rep.samples);
    // model stacks are root-first: the leaf of a busy sample is the last element
    let busy = sess.cpu.iter().find(|s| matches!(s.state, fta_prof_model::CpuState::Running) && s.stack.iter().any(|f| f.func.contains("hot_busy_loop"))).expect("running sample in hot_busy_loop");
    let pos = busy.stack.iter().position(|f| f.func.contains("hot_busy_loop")).unwrap();
    assert!(pos > 0, "hot_busy_loop should not be the root frame");
    assert!(sess.cpu.iter().any(|s| matches!(&s.state, fta_prof_model::CpuState::Waiting { reason } if reason == "sleep")));
    let json = serde_json::to_string(&sess).unwrap();
    let back: fta_prof_model::Session = serde_json::from_str(&json).unwrap();
    assert_eq!(back.cpu.len(), sess.cpu.len());
}

fn python() -> Option<String> {
    for p in ["python", "python3"] {
        if std::process::Command::new(p).arg("-c").arg("import sys; assert sys.version_info >= (3, 8)").status().map(|s| s.success()).unwrap_or(false) { return Some(p.into()); }
    }
    None
}

#[test]
fn python_hot_function_and_waits() {
    let _serial = serial();
    let Some(py) = python() else { eprintln!("SKIP: no python"); return };
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/py_hot.py");
    let cfg = Cfg { target: Target::Spawn(vec![py, script.into(), "2".into()]), ..Default::default() };
    let (r, _) = fta_cpu_prof::profile(&cfg).unwrap();
    eprintln!("python {:?}\nhot py {:?}\ncats {:?}", r.python, &r.hot_python_functions[..r.hot_python_functions.len().min(3)], r.category_totals);
    assert!(r.python.detected);
    let run: u64 = r.category_totals.values().sum();
    assert!(*r.category_totals.get("interpreter").unwrap_or(&0) as f64 > 0.5 * run as f64, "interpreter share {:?}", r.category_totals);
    assert!(r.findings().iter().any(|f| f.id == "python-overhead"));
    if r.python.frames_recovered {
        assert!(r.hot_python_functions[0].0.starts_with("hot_python_function"), "{:?}", r.hot_python_functions);
        assert!(r.folded_cpu.iter().any(|(k, _)| k.contains("py:outer_step (py_hot.py);py:hot_python_function (py_hot.py)")));
        // the sleeping Python thread: blocked in sleep (with GIL re-acquire waits allowed)
        let sleeper_sleep: u64 = r.threads.iter().map(|t| *t.waiting.get("sleep").unwrap_or(&0)).sum();
        assert!(sleeper_sleep > 100, "sleep waits {sleeper_sleep}");
    } else {
        eprintln!("NOTE: Python frames not recovered: {}", r.python.reason);
    }
}

#[test]
fn stop_handle_from_another_thread() {
    let _serial = serial();
    let mut child = std::process::Command::new(FIX).args(["mixed", "10"]).spawn().unwrap();
    std::thread::sleep(Duration::from_millis(200));
    let h = fta_cpu_prof::StopHandle::new();
    let running = fta_cpu_prof::start(Cfg { target: Target::Attach(child.id()), stop: Some(h.clone()), ..Default::default() });
    assert!(!running.stop_handle().is_stopped());
    let h2 = h.clone();
    let stopper = std::thread::spawn(move || { std::thread::sleep(Duration::from_millis(600)); h2.stop(); Instant::now() });
    let (rep, samples) = running.join().expect("join");
    let stopped_at = stopper.join().unwrap();
    let lag = stopped_at.elapsed();
    // the attached target keeps running after an early stop
    assert!(child.try_wait().unwrap().is_none(), "attached target must survive the stop");
    let _ = child.kill();
    let _ = child.wait();
    eprintln!("stop→return {lag:?}, wall {:.2}s, {} samples", rep.wall_ns as f64 / 1e9, samples.len());
    assert!(h.is_stopped());
    assert!(lag < Duration::from_millis(1500), "stop took {lag:?}");
    assert!(rep.wall_ns < 2_000_000_000 && !samples.is_empty());
}

/// CPython interpreters on this machine, by minor version (3.10..=3.14), from the `py` launcher,
/// uv's managed installs and `FTA_TEST_PYTHONS` (`;`-separated paths).
fn pythons_by_minor() -> std::collections::BTreeMap<u32, String> {
    let mut cands: Vec<String> = std::env::var("FTA_TEST_PYTHONS").map(|s| s.split(';').map(String::from).collect()).unwrap_or_default();
    if let Ok(o) = std::process::Command::new("py").arg("-0p").output() {
        for l in String::from_utf8_lossy(&o.stdout).lines() {
            if let Some(i) = l.find(":\\") { cands.push(l[i - 1..].trim().to_string()); }
        }
    }
    if let Some(ad) = std::env::var_os("APPDATA") {
        if let Ok(rd) = std::fs::read_dir(std::path::Path::new(&ad).join("uv").join("python")) {
            for e in rd.flatten() { cands.push(e.path().join("python.exe").to_string_lossy().into_owned()); }
        }
    }
    let mut out = std::collections::BTreeMap::new();
    for c in cands {
        if !std::path::Path::new(&c).is_file() { continue; }
        let Ok(o) = std::process::Command::new(&c).args(["-c", "import sys; print(sys.version_info[1], int(getattr(sys, '_is_gil_enabled', lambda: True)()))"]).output() else { continue };
        let s = String::from_utf8_lossy(&o.stdout);
        let mut it = s.split_whitespace();
        let (Some(Ok(minor)), Some("1")) = (it.next().map(|m| m.parse::<u32>()), it.next()) else { continue };
        if (10..=14).contains(&minor) { out.entry(minor).or_insert(c); }
    }
    out
}

#[test]
fn python_frames_every_installed_version() {
    let _serial = serial();
    let pys = pythons_by_minor();
    if pys.is_empty() { eprintln!("SKIP: no CPython 3.10–3.14 found"); return; }
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/py_hot.py");
    let mut failed = vec![];
    for (minor, py) in &pys {
        let cfg = Cfg { target: Target::Spawn(vec![py.clone(), script.into(), "1.5".into()]), ..Default::default() };
        let (r, _) = fta_cpu_prof::profile(&cfg).unwrap();
        let top = r.hot_python_functions.first().map(|h| h.0.clone()).unwrap_or_default();
        let chain = r.folded_cpu.iter().any(|(k, _)| k.contains("py:outer_step (py_hot.py);py:hot_python_function (py_hot.py)"));
        eprintln!("3.{minor}: {:?} top {top:?} chain {chain}", r.python);
        // line 8 is the loop body of hot_python_function
        if !(r.python.frames_recovered && top.starts_with("hot_python_function") && top.ends_with("py_hot.py:8)") && chain) {
            failed.push(format!("3.{minor} ({py}): {:?} top {top:?} chain {chain}", r.python));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

// ---- ETW backend (only when the test process is elevated)

#[cfg(windows)]
fn etw(args: &[&str]) -> Option<CpuReport> {
    if !fta_cpu_prof::win::is_admin() { eprintln!("SKIP: not elevated, ETW backend not testable"); return None; }
    let mut cmd = vec![FIX.to_string()];
    cmd.extend(args.iter().map(|s| s.to_string()));
    let cfg = Cfg { target: Target::Spawn(cmd), backend: fta_cpu_prof::BackendPref::Etw, ..Default::default() };
    let (rep, samples) = fta_cpu_prof::profile(&cfg).expect("etw profile");
    assert_eq!(rep.backend.name, "windows-etw");
    assert!(!samples.is_empty());
    eprintln!("etw notes {:?}\npmu {:?}", rep.notes, rep.pmu);
    Some(rep)
}

#[cfg(windows)]
#[test]
fn etw_busy_hot_function() {
    let _serial = serial();
    let Some(r) = etw(&["busy", "1.5"]) else { return };
    let total: u64 = r.folded_cpu.iter().map(|x| x.1).sum();
    let in_hot: u64 = r.folded_cpu.iter().filter(|(k, _)| k.contains("hot_busy_loop")).map(|x| x.1).sum();
    eprintln!("hot {:?}", &r.hot_functions[..r.hot_functions.len().min(4)]);
    assert!(total > 1000, "running samples {total}");
    assert!(in_hot as f64 > 0.8 * total as f64, "hot_busy_loop in {in_hot}/{total}");
}

#[cfg(windows)]
#[test]
fn etw_lock_and_sleep_waits() {
    let _serial = serial();
    let Some(r) = etw(&["lock", "1.5"]) else { return };
    let lock: u64 = r.threads.iter().filter(|t| t.name.starts_with("locker")).map(|t| *t.waiting.get("lock").unwrap_or(&0)).sum();
    let all: u64 = r.threads.iter().filter(|t| t.name.starts_with("locker")).map(|t| t.samples).sum();
    eprintln!("locker lock-wait {lock}/{all}");
    assert!(lock as f64 > 0.3 * all as f64, "lock waits {lock}/{all}");
    assert!(r.findings().iter().any(|f| f.id == "lock-contention"));
    let Some(r) = etw(&["mixed", "1.5"]) else { return };
    let s = thread(&r, "sleeper");
    let b = thread(&r, "busy");
    eprintln!("sleeper {s:?}\nbusy {b:?}");
    assert!(*s.waiting.get("sleep").unwrap_or(&0) as f64 > 0.8 * s.samples as f64, "sleeper {s:?}");
    assert!(b.running as f64 > 0.8 * b.samples as f64, "busy {b:?}");
}

#[cfg(windows)]
#[test]
fn etw_oversubscription_and_stop() {
    let _serial = serial();
    let Some(r) = etw(&["oversub", "1.5"]) else { return };
    eprintln!("runnable mean {:.1} max {} over {}/{}", r.mean_runnable, r.max_runnable, r.oversubscribed_ticks, r.runnable_observations);
    assert!(r.findings().iter().any(|f| f.id == "cpu-oversubscription"));
    let mut child = std::process::Command::new(FIX).args(["busy", "10"]).spawn().unwrap();
    std::thread::sleep(Duration::from_millis(200));
    let run = fta_cpu_prof::start(Cfg { target: Target::Attach(child.id()), backend: fta_cpu_prof::BackendPref::Etw, ..Default::default() });
    std::thread::sleep(Duration::from_millis(700));
    let t = Instant::now();
    let (rep, _) = run.stop().unwrap();
    let el = t.elapsed();
    assert!(child.try_wait().unwrap().is_none());
    let _ = child.kill();
    let _ = child.wait();
    eprintln!("etw stop→results {el:?}");
    assert!(el < Duration::from_secs(3), "{el:?}");
    assert!(rep.folded_cpu.iter().any(|(k, _)| k.contains("hot_busy_loop")));
}

#[cfg(windows)]
#[test]
fn etw_python_frames() {
    let _serial = serial();
    if !fta_cpu_prof::win::is_admin() { eprintln!("SKIP: not elevated"); return; }
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/py_hot.py");
    for (minor, py) in pythons_by_minor() {
        let cfg = Cfg { target: Target::Spawn(vec![py.clone(), script.into(), "1.5".into()]), backend: fta_cpu_prof::BackendPref::Etw, ..Default::default() };
        let (r, _) = fta_cpu_prof::profile(&cfg).unwrap();
        let top = r.hot_python_functions.first().map(|h| h.0.clone()).unwrap_or_default();
        eprintln!("etw 3.{minor}: {:?} top {top:?}", r.python);
        assert!(r.python.frames_recovered && top.starts_with("hot_python_function"), "3.{minor}: {:?} {top}", r.python);
    }
}
