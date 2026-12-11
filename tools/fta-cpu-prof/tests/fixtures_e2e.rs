//! End-to-end: profile real fixture processes and check the profiler finds what they do.
use fta_cpu_prof::{Cfg, CpuReport, Target};
use std::time::{Duration, Instant};

const FIX: &str = env!("CARGO_BIN_EXE_fta-cpu-fixture");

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
    let r = run(&["oversub", "2.0"]);
    eprintln!("runnable mean {:.1} max {} cores {} oversub {}/{} obs, ticks {}", r.mean_runnable, r.max_runnable, r.cores, r.oversubscribed_ticks, r.runnable_observations, r.ticks);
    assert!(r.max_runnable > r.cores, "max runnable {} cores {}", r.max_runnable, r.cores);
    assert!(r.findings().iter().any(|f| f.id == "cpu-oversubscription"));
}

#[test]
fn attach_and_stop_returns_fast() {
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
