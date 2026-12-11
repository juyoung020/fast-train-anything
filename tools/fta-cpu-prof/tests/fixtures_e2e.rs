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
    let nf = r.native_frames.iter().find(|f| f.label.contains("hot_busy_loop")).expect("native frame ref for hot_busy_loop");
    assert!(nf.module_path.ends_with(if cfg!(windows) { "fta-cpu-fixture.exe" } else { "fta-cpu-fixture" }) && nf.rva > 0, "{nf:?}");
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
    // explicit list first (Linux: the system python may be a version without frame support)
    if let Some(p) = std::env::var("FTA_TEST_PYTHONS").ok().and_then(|s| s.split(';').next().map(String::from)).filter(|s| !s.is_empty()) { return Some(p); }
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
fn pythons_by_minor() -> std::collections::BTreeMap<u32, String> { pythons(true) }

/// free-threaded (GIL disabled) interpreters, by minor
fn pythons_free_threaded() -> std::collections::BTreeMap<u32, String> { pythons(false) }

fn pythons(gil: bool) -> std::collections::BTreeMap<u32, String> {
    let mut cands: Vec<String> = std::env::var("FTA_TEST_PYTHONS").map(|s| s.split(';').map(String::from).collect()).unwrap_or_default();
    if let Ok(o) = std::process::Command::new("py").arg("-0p").output() {
        for l in String::from_utf8_lossy(&o.stdout).lines() {
            if let Some(i) = l.find(":\\") { cands.push(l[i - 1..].trim().to_string()); }
        }
    }
    if let Some(ad) = std::env::var_os("APPDATA") {
        if let Ok(rd) = std::fs::read_dir(std::path::Path::new(&ad).join("uv").join("python")) {
            for e in rd.flatten() {
                cands.push(e.path().join("python.exe").to_string_lossy().into_owned());
                if let Ok(fs) = std::fs::read_dir(e.path()) {
                    for f in fs.flatten() { let n = f.file_name().to_string_lossy().into_owned(); if n.starts_with("python3") && n.ends_with("t.exe") { cands.push(f.path().to_string_lossy().into_owned()); } }
                }
            }
        }
    }
    let mut out = std::collections::BTreeMap::new();
    for c in cands {
        if !std::path::Path::new(&c).is_file() { continue; }
        let Ok(o) = std::process::Command::new(&c).args(["-c", "import sys; print(sys.version_info[1], int(getattr(sys, '_is_gil_enabled', lambda: True)()))"]).output() else { continue };
        let s = String::from_utf8_lossy(&o.stdout);
        let mut it = s.split_whitespace();
        let (Some(Ok(minor)), Some(g)) = (it.next().map(|m| m.parse::<u32>()), it.next()) else { continue };
        if (g == "1") != gil { continue; }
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

fn gil_run(py: &str, block: bool, backend: fta_cpu_prof::BackendPref) -> CpuReport {
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/py_gil.py");
    let mut cmd = vec![py.to_string(), script.into(), "1.5".into()];
    if !block { cmd.push("noblock".into()); }
    let cfg = Cfg { target: Target::Spawn(cmd), backend, ..Default::default() };
    fta_cpu_prof::profile(&cfg).unwrap().0
}

fn share(r: &CpuReport, name: &str) -> f64 {
    r.gil.holder_share.iter().find(|(k, _)| k.contains(name)).map(|x| *x.1).unwrap_or(0.0)
}

fn check_gil(tag: &str, r: &CpuReport, nb: &CpuReport) -> Result<(), String> {
    eprintln!("{tag}: gil {:?}\n{tag} noblock: gil {:?}", r.gil, nb.gil);
    if !r.gil.available { return Err(format!("{tag}: GIL not read: {}", r.gil.reason)); }
    // the blocker holds the GIL ~20 of every ~25 ms it owns it, sleeping
    let blocked = r.gil.held_waiting as f64 / r.gil.held.max(1) as f64;
    if blocked < 0.25 { return Err(format!("{tag}: held while blocked {:.3}", blocked)); }
    if share(r, "py-gil-blocker") < 0.25 { return Err(format!("{tag}: blocker share {:.2}", share(r, "py-gil-blocker"))); }
    if share(r, "py-sleeper") > 0.1 { return Err(format!("{tag}: sleeper share {:.2}", share(r, "py-sleeper"))); }
    if share(nb, "py-spin") < 0.5 { return Err(format!("{tag}: spinner share without blocker {:.2}", share(nb, "py-spin"))); }
    if nb.gil.held_waiting as f64 > 0.05 * nb.gil.held as f64 { return Err(format!("{tag}: noblock held-waiting {}/{}", nb.gil.held_waiting, nb.gil.observed)); }
    if !r.findings().iter().any(|f| f.id == "gil-held-while-blocked") { return Err(format!("{tag}: no gil-held-while-blocked finding")); }
    if nb.findings().iter().any(|f| f.id == "gil-held-while-blocked") { return Err(format!("{tag}: false gil finding")); }
    Ok(())
}

#[cfg(windows)]
#[test]
fn gil_holder_every_installed_version() {
    let _serial = serial();
    let pys = pythons_by_minor();
    if pys.is_empty() { eprintln!("SKIP: no CPython found"); return; }
    let mut failed = vec![];
    for (minor, py) in &pys {
        let (r, nb) = (gil_run(py, true, fta_cpu_prof::BackendPref::UserMode), gil_run(py, false, fta_cpu_prof::BackendPref::UserMode));
        if let Err(e) = check_gil(&format!("3.{minor} user"), &r, &nb) { failed.push(e); }
        if fta_cpu_prof::win::is_admin() {
            let (r, nb) = (gil_run(py, true, fta_cpu_prof::BackendPref::Etw), gil_run(py, false, fta_cpu_prof::BackendPref::Etw));
            if let Err(e) = check_gil(&format!("3.{minor} etw"), &r, &nb) { failed.push(e); }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

#[cfg(windows)]
#[test]
fn etw_wakers_and_run_queue_latency() {
    let _serial = serial();
    let Some(r) = etw(&["lock", "1.5"]) else { return };
    eprintln!("wakers {:#?}", &r.offcpu.wakers[..r.offcpu.wakers.len().min(6)]);
    let lockw: Vec<_> = r.offcpu.wakers.iter().filter(|w| w.0.starts_with("[wait:lock]")).collect();
    assert!(!lockw.is_empty(), "no lock waker");
    // the lock is released by another locker thread: its stack is in the fixture
    let in_fixture: u64 = lockw.iter().filter(|w| w.0.split(" <- ").nth(1).unwrap_or("").contains("fta-cpu-fixture")).map(|w| w.1).sum();
    let all: u64 = lockw.iter().map(|w| w.1).sum();
    assert!(in_fixture as f64 > 0.8 * all as f64, "lock wakers in fixture {in_fixture}/{all}");
    let f = r.findings();
    let lc = f.iter().find(|f| f.id == "lock-contention").expect("lock-contention");
    assert!(lc.evidence.contains("<-"), "{}", lc.evidence);

    let Some(m) = etw(&["mixed", "1.5"]) else { return };
    let sl: u64 = m.offcpu.wakers.iter().filter(|w| w.0.contains("sleepy_thread") || w.0.starts_with("[wait:sleep]")).filter(|w| w.0.contains("[kernel: timer")).map(|w| w.1).sum();
    assert!(sl > 1000, "sleeper woken by timer {sl}: {:?}", m.offcpu.wakers);

    let Some(o) = etw(&["oversub", "1.5"]) else { return };
    let q = &o.offcpu;
    eprintln!("runq events {} mean {:.0} p50 {:.0} p99 {:.0} max {:.0} hist {:?}", q.runq_events, q.runq_mean_us, q.runq_p50_us, q.runq_p99_us, q.runq_max_us, q.runq_latency_us);
    assert!(q.runq_events > 1000);
    assert_eq!(q.runq_latency_us.iter().map(|x| x.1).sum::<u64>(), q.runq_events);
    assert!(q.runq_p99_us > 1000.0, "3x oversubscribed: p99 {}", q.runq_p99_us);
    assert!(q.runq_p50_us <= q.runq_p99_us && q.runq_p99_us <= q.runq_max_us);
    assert!(o.findings().iter().any(|f| f.id == "run-queue-latency"));
    // a single busy thread on an idle machine waits little
    let Some(b) = etw(&["busy", "1.5"]) else { return };
    assert!(b.offcpu.runq_p50_us < o.offcpu.runq_p50_us, "busy p50 {} vs oversub {}", b.offcpu.runq_p50_us, o.offcpu.runq_p50_us);
}

#[cfg(windows)]
#[test]
fn etw_allocation_sampling() {
    let _serial = serial();
    let Some(r) = etw(&["alloc", "1.5"]) else { return };
    let a = &r.alloc;
    let est: u64 = a.folded.iter().map(|x| x.1).sum();
    eprintln!("alloc events {} bytes {} sampled {} est {} top {:?}", a.events, a.bytes, a.sampled, est, a.folded.iter().take(5).map(|(k, v)| (k.rsplit(';').take(4).collect::<Vec<_>>(), *v)).collect::<Vec<_>>());
    assert!(a.available && a.events > 100, "{a:?}");
    let in_fn: u64 = a.folded.iter().filter(|x| x.0.contains("alloc_big_buffers")).map(|x| x.1).sum();
    assert!(in_fn as f64 > 0.9 * est as f64, "alloc_big_buffers {in_fn}/{est}");
    let err = (est as f64 - a.bytes as f64).abs() / a.bytes as f64;
    assert!(err < 0.1, "estimate {est} vs exact {} ({:.1}%)", a.bytes, err * 100.0);
}

#[test]
fn python_frames_free_threaded() {
    let _serial = serial();
    let pys = pythons_free_threaded();
    if pys.is_empty() { eprintln!("SKIP: no free-threaded CPython found"); return; }
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/py_hot.py");
    for (minor, py) in &pys {
        let cfg = Cfg { target: Target::Spawn(vec![py.clone(), script.into(), "1.5".into()]), ..Default::default() };
        let (r, _) = fta_cpu_prof::profile(&cfg).unwrap();
        let top = r.hot_python_functions.first().map(|h| h.0.clone()).unwrap_or_default();
        let chain = r.folded_cpu.iter().any(|(k, _)| k.contains("py:outer_step (py_hot.py);py:hot_python_function (py_hot.py)"));
        eprintln!("3.{minor}t: {:?} top {top:?} chain {chain} gil {:?}", r.python, r.gil.reason);
        assert!(r.python.frames_recovered && top.starts_with("hot_python_function") && top.contains("py_hot.py:8") && chain, "3.{minor}t");
        assert!(!r.gil.available, "free-threaded: no GIL");
    }
}

// ---------------- Linux parity (needs root: tracepoints + raw PMCs) ----------------

#[cfg(target_os = "linux")]
fn root() -> bool { unsafe { libc_geteuid() == 0 } }
#[cfg(target_os = "linux")]
extern "C" { #[link_name = "geteuid"] fn libc_geteuid() -> u32; }

#[cfg(target_os = "linux")]
#[test]
fn linux_wakers_and_run_queue_latency() {
    let _serial = serial();
    if !root() { eprintln!("SKIP: not root"); return; }
    let r = run(&["lock", "1.5"]);
    eprintln!("offcpu {} wakers {:#?}", r.offcpu.reason, &r.offcpu.wakers[..r.offcpu.wakers.len().min(5)]);
    assert!(r.offcpu.available, "{}", r.offcpu.reason);
    let lockw: Vec<_> = r.offcpu.wakers.iter().filter(|w| w.0.starts_with("[wait:lock]")).collect();
    let all: u64 = lockw.iter().map(|w| w.1).sum();
    let in_fixture: u64 = lockw.iter().filter(|w| w.0.split(" <- ").nth(1).unwrap_or("").contains("fta-cpu-fixture")).map(|w| w.1).sum();
    assert!(all > 0 && in_fixture as f64 > 0.8 * all as f64, "lock wakers in fixture {in_fixture}/{all}");
    let m = run(&["mixed", "1.5"]);
    let sl: u64 = m.offcpu.wakers.iter().filter(|w| w.0.starts_with("[wait:sleep]") && w.0.contains("[kernel: timer")).map(|w| w.1).sum();
    assert!(sl > 500, "sleeper woken by timer {sl}: {:?}", m.offcpu.wakers);
    let o = run(&["oversub", "1.5"]);
    let q = &o.offcpu;
    eprintln!("runq events {} mean {:.0} p50 {:.0} p99 {:.0} max {:.0} hist {:?}", q.runq_events, q.runq_mean_us, q.runq_p50_us, q.runq_p99_us, q.runq_max_us, q.runq_latency_us);
    assert!(q.runq_events > 1000);
    assert_eq!(q.runq_latency_us.iter().map(|x| x.1).sum::<u64>(), q.runq_events);
    assert!(q.runq_p99_us > 1000.0, "3x oversubscribed: p99 {}", q.runq_p99_us);
    let b = run(&["busy", "1.5"]);
    assert!(b.offcpu.runq_p50_us < o.offcpu.runq_p50_us, "busy p50 {} vs oversub {}", b.offcpu.runq_p50_us, o.offcpu.runq_p50_us);
}

#[cfg(target_os = "linux")]
#[test]
fn linux_allocation_sampling() {
    let _serial = serial();
    if !root() { eprintln!("SKIP: not root"); return; }
    let r = run(&["alloc", "1.5"]);
    let a = &r.alloc;
    let est: u64 = a.folded.iter().map(|x| x.1).sum();
    eprintln!("alloc {} events {} bytes {} sampled {} est {} top {:?}", a.reason, a.events, a.bytes, a.sampled, est, a.folded.iter().take(3).map(|(k, v)| (k.rsplit(';').take(4).collect::<Vec<_>>(), *v)).collect::<Vec<_>>());
    assert!(a.available && a.events > 100, "{a:?}");
    let in_fn: u64 = a.folded.iter().filter(|x| x.0.contains("alloc_big_buffers")).map(|x| x.1).sum();
    assert!(in_fn as f64 > 0.9 * est as f64, "alloc_big_buffers {in_fn}/{est}");
    let err = (est as f64 - a.bytes as f64).abs() / a.bytes as f64;
    assert!(err < 0.1, "estimate {est} vs exact {} ({:.1}%)", a.bytes, err * 100.0);
}

#[cfg(target_os = "linux")]
#[test]
fn linux_topdown_zen() {
    let _serial = serial();
    if !root() { eprintln!("SKIP: not root"); return; }
    let r = run(&["busy", "1.5"]);
    eprintln!("pmu {:?}", r.pmu);
    if r.pmu.topdown.is_empty() { assert!(!r.pmu.topdown_reason.is_empty()); eprintln!("SKIP: {}", r.pmu.topdown_reason); return; }
    let g = |k: &str| r.pmu.topdown[k];
    let l1 = g("l1.retiring") + g("l1.frontend_bound") + g("l1.backend_bound") + g("l1.bad_speculation") + g("l1.smt_contention");
    assert!((0.85..=1.15).contains(&l1), "L1 sums to {l1}");
    for k in ["frontend", "bad_speculation", "backend"] {
        let l2: f64 = r.pmu.topdown.iter().filter(|(n, _)| n.starts_with(&format!("l2.{k}"))).map(|x| *x.1).sum();
        let p = g(&format!("l1.{}", if k == "frontend" { "frontend_bound" } else if k == "backend" { "backend_bound" } else { "bad_speculation" }));
        assert!((l2 - p).abs() < 1e-9, "{k}: L2 {l2} vs L1 {p}");
    }
    // retiring = retired ops / (width × cycles): at IPC ≈ 1.7 on an 8-wide core ≈ 0.2
    let ipc = r.pmu.ipc.unwrap_or(0.0);
    assert!(g("l1.retiring") > 0.5 * ipc / 8.0 && g("l1.retiring") < 2.0 * ipc / 6.0, "retiring {} vs ipc {ipc}", g("l1.retiring"));
}

#[cfg(target_os = "linux")]
#[test]
fn linux_gil_holder() {
    let _serial = serial();
    let pys: Vec<String> = std::env::var("FTA_TEST_PYTHONS").map(|s| s.split(';').map(String::from).collect()).unwrap_or_default();
    if pys.is_empty() { eprintln!("SKIP: set FTA_TEST_PYTHONS"); return; }
    let mut failed = vec![];
    for py in &pys {
        let (r, nb) = (gil_run(py, true, fta_cpu_prof::BackendPref::Auto), gil_run(py, false, fta_cpu_prof::BackendPref::Auto));
        if let Err(e) = check_gil(py, &r, &nb) { failed.push(e); }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}
