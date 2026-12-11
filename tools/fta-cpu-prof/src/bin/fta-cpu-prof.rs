//! fta-cpu-prof CLI.
//!   fta-cpu-prof run [--hz N] [--secs S] [--out DIR] [--backend auto|user|etw] -- <cmd...>
//!   fta-cpu-prof attach --pid P [--secs S] [--hz N] [--out DIR]     (Enter or Ctrl-C-free stop: type "stop")
//! Writes DIR/cpu_report.json, DIR/cpu.folded, DIR/cpu_wait.folded, DIR/session.json; prints a short summary.
use fta_cpu_prof::{BackendPref, Cfg, Target};
use std::time::Duration;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() { eprintln!("usage: fta-cpu-prof run|attach ..."); std::process::exit(2); }
    let mut cfg = Cfg::default();
    let mut out = std::path::PathBuf::from(".fta-prof/cpu");
    let mut i = 1;
    let mut cmd = vec![];
    let mut pid = None;
    let mut interactive = false;
    while i < args.len() {
        match args[i].as_str() {
            "--hz" => { cfg.hz = args[i + 1].parse().unwrap(); i += 2; }
            "--secs" => { cfg.duration = Some(Duration::from_secs_f64(args[i + 1].parse().unwrap())); i += 2; }
            "--out" => { out = args[i + 1].clone().into(); i += 2; }
            "--pid" => { pid = Some(args[i + 1].parse::<u32>().unwrap()); i += 2; }
            "--no-python" => { cfg.python = false; i += 1; }
            "--backend" => {
                cfg.backend = match args[i + 1].as_str() { "auto" => BackendPref::Auto, "user" | "usermode" => BackendPref::UserMode, "etw" => BackendPref::Etw, b => { eprintln!("unknown backend {b} (auto|user|etw)"); std::process::exit(2); } };
                i += 2;
            }
            "--interactive" => { interactive = true; i += 1; }
            "--" => { cmd = args[i + 1..].to_vec(); break; }
            a => { eprintln!("unknown arg {a}"); std::process::exit(2); }
        }
    }
    cfg.target = match args[0].as_str() {
        "run" => Target::Spawn(cmd),
        "attach" => Target::Attach(pid.expect("--pid")),
        _ => { eprintln!("unknown subcommand"); std::process::exit(2); }
    };
    let res = if interactive {
        let r = fta_cpu_prof::start(cfg);
        eprintln!("profiling… press Enter to stop");
        let mut s = String::new();
        let _ = std::io::stdin().read_line(&mut s);
        r.stop()
    } else {
        fta_cpu_prof::profile(&cfg)
    };
    let (rep, samples) = match res { Ok(x) => x, Err(e) => { eprintln!("error: {e}"); std::process::exit(1); } };
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("cpu_report.json"), serde_json::to_string_pretty(&rep).unwrap()).unwrap();
    std::fs::write(out.join("cpu.folded"), rep.folded_text(false)).unwrap();
    let wait: String = rep.folded_wait.iter().map(|(k, v)| format!("{k} {v}\n")).collect();
    std::fs::write(out.join("cpu_wait.folded"), wait).unwrap();
    let mut sess = fta_prof_model::Session::default();
    sess.cpu = samples;
    sess.findings = rep.findings();
    std::fs::write(out.join("session.json"), serde_json::to_string(&sess).unwrap()).unwrap();
    println!("backend: {} (admin={}) — {}", rep.backend.name, rep.backend.admin, rep.backend.reason);
    println!("pid {} wall {:.2}s ticks {} ({:.0} Hz, sampler {:.0} us/tick) samples {} dropped {}", rep.pid, rep.wall_ns as f64 / 1e9, rep.ticks, rep.hz_achieved, rep.sampler_ns_per_tick / 1e3, rep.samples, rep.dropped);
    println!("states: {:?}", rep.state_totals);
    println!("categories (running): {:?}", rep.category_totals);
    println!("python: {:?}", rep.python);
    println!("pmu: {}", if rep.pmu.available { format!("IPC {:?} cycles {:?} instr {:?} cache-miss {:?} branch-miss {:?}", rep.pmu.ipc, rep.pmu.cycles, rep.pmu.instructions, rep.pmu.cache_misses, rep.pmu.branch_misses) } else { format!("n/a ({})", rep.pmu.reason) });
    println!("runnable mean {:.2} max {} (cores {}), oversubscribed ticks {}, sys ready mean {:.1}", rep.mean_runnable, rep.max_runnable, rep.cores, rep.oversubscribed_ticks, rep.system_ready_mean);
    println!("ctx switches {} ({:.0}/s), page faults {} ({:.0}/s)", rep.context_switches, rep.context_switch_rate_hz, rep.page_faults, rep.page_fault_rate_hz);
    println!("hot functions:");
    for (f, n) in rep.hot_functions.iter().take(8) { println!("  {n:6}  {f}"); }
    if !rep.hot_python_functions.is_empty() { println!("hot python (innermost frame, with line):"); }
    for (f, n) in rep.hot_python_functions.iter().take(5) { println!("  {n:6}  {f}"); }
    println!("threads:");
    for t in &rep.threads { println!("  tid {} {:12} samples {} run {} ready {} wait {:?} cat {:?} cs {}", t.tid, t.name, t.samples, t.running, t.ready, t.waiting, t.categories, t.context_switches); }
    println!("top wait stacks:");
    for (k, v) in rep.folded_wait.iter().take(3) { let p: Vec<&str> = k.split(';').collect(); println!("  {v:6}  {} … {}", p[0], p[p.len().saturating_sub(3)..].join(";")); }
    for n in &rep.notes { println!("note: {n}"); }
    println!("findings:");
    for f in rep.findings() { println!("  {} sev {:.2} @ {} — {} → {:?}", f.id, f.severity, f.where_, f.evidence, f.techniques); }
    println!("wrote {}", out.display());
}
