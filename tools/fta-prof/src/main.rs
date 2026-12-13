use fta_prof::{output, run, steady::SteadyCfg};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const USAGE: &str = "fta-prof — CPU+GPU profiler
usage:
  fta-prof [--json] run [--mode trace|deep] [--kernel <regex>] [--top-k 3] [--deep-budget 20] [--skip-launches 0]
                        [--hot-pcs 32] [--hot-lines 20] [--contract contract.yaml]
                        [--out <dir>] [--budget 60] [--no-steady] [--hz 250] [--no-gpu]
                        [--steps-file f] [--hold-until f --hold-budget 120] [--env-per-step N] -- <cmd...>
  fta-prof [--json] launch [--out <dir>] -- <cmd...>        (start with dormant GPU trace; attach later)
  fta-prof [--json] attach --pid <pid> [--secs|--budget 10] [--no-steady] [--out <dir>] [--contract c.yaml]
  fta-prof [--json] daemon [--out <dir>] [--budget 0] [--window 1] [--overhead 1.0] [--threshold 1.2] [--keep 3] (-- <cmd...> | --pid <pid>)
  fta-prof [--json] trigger <daemon-dir> capture|stop
  fta-prof [--json] flame <dir> [--gpu] [--top 15] [--depth 12] [--min-pct 1]
  fta-prof [--json] roofline [<dir>] [--measure] [--force]
  fta-prof [--json] static <binary>
  fta-prof [--json] report <dir> [--contract c.yaml]
  fta-prof [--json] diff <dirA> <dirB> [--limit 20]
  fta-prof [--json] findings <dir> [--min-severity 0.05] [--id <rule>]
  fta-prof [--json] whatif <dir> <kernel:<regex>:<scale> | api:<regex>:<scale> | cpu:<scale> | memcpy:<scale> | remove:gpu-idle | remove:sync | remove:memcpy | finding:<id>>
  fta-prof [--json] merge <dir> <dir>... [--warmup 5]   (multi-rank: align steps, find stragglers)
  fta-prof [--json] query <dir> ['SELECT ... FROM gpu|cpu|kernels|device|findings ...']
  fta-prof [--json] otlp <dir> [--endpoint http://host:4318/v1development/profiles]
  fta-prof [--json] check [--tool memcheck|initcheck|racecheck|all] [--kernel <regex>] [--max-launches N] [--budget s] [--timeout 600] [--out <dir>] -- <cmd...>
  fta-prof [--json] symbolize <binary> <hexaddr|kernel+off>[,...]
  fta-prof mcp";

struct Args { pos: Vec<String>, flags: Vec<(String, Option<String>)>, tail: Vec<String> }
const BOOL_FLAGS: &[&str] = &["no-steady", "no-gpu", "json", "gpu", "measure", "force"];

fn parse(v: &[String]) -> Args {
    let mut a = Args { pos: vec![], flags: vec![], tail: vec![] };
    let mut i = 0;
    while i < v.len() {
        let x = &v[i];
        if x == "--" { a.tail = v[i + 1..].to_vec(); break; }
        if let Some(f) = x.strip_prefix("--") {
            if let Some((k, val)) = f.split_once('=') { a.flags.push((k.into(), Some(val.into()))); }
            else if BOOL_FLAGS.contains(&f) || i + 1 >= v.len() { a.flags.push((f.into(), None)); }
            else { a.flags.push((f.into(), Some(v[i + 1].clone()))); i += 1; }
        } else { a.pos.push(x.clone()); }
        i += 1;
    }
    a
}
impl Args {
    fn get(&self, k: &str) -> Option<&str> { self.flags.iter().rev().find(|f| f.0 == k).and_then(|f| f.1.as_deref()) }
    fn has(&self, k: &str) -> bool { self.flags.iter().any(|f| f.0 == k) }
    fn num(&self, k: &str, d: f64) -> Result<f64, String> { self.get(k).map(|s| s.parse::<f64>().map_err(|_| format!("--{k}: not a number: {s}"))).unwrap_or(Ok(d)) }
}

fn emit(json_mode: bool, v: &Value, human: impl FnOnce() -> String) {
    if json_mode { println!("{v}"); } else { println!("{}", human()); }
}

fn bundle_from_dir(dir: &Path, contract: Option<&Path>) -> Result<output::Bundle, String> {
    let s = output::load_session(dir)?;
    let mut info = output::load_run(dir);
    info.notes.retain(|n| !n.starts_with("contract:") && !n.starts_with("profiler overhead"));
    run::finish(s, contract, info)
}

fn summary_out(b: &output::Bundle, dir: &Path) -> Value {
    let mut v = output::summary(b);
    v["dir"] = json!(dir.display().to_string());
    v
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let json_mode = raw.iter().take_while(|x| *x != "--").any(|x| x == "--json");
    let a = parse(&raw);
    let r = real_main(&a, json_mode);
    if let Err(e) = r {
        if json_mode { println!("{}", json!({"verdict": "fail", "error": e})); } else { eprintln!("fta-prof: {e}"); }
        std::process::exit(1);
    }
}

fn real_main(a: &Args, js: bool) -> Result<(), String> {
    let cmd = a.pos.first().map(String::as_str).unwrap_or("");
    let contract = a.get("contract").map(PathBuf::from);
    match cmd {
        "run" => {
            let o = run::Opts {
                cmd: a.tail.clone(),
                mode: a.get("mode").unwrap_or("trace").into(),
                kernel: a.get("kernel").map(String::from),
                top_k: a.num("top-k", 3.0)? as usize,
                deep_budget_s: a.num("deep-budget", 20.0)?,
                skip_launches: a.num("skip-launches", 0.0)? as u32,
                hot_pcs: a.num("hot-pcs", 32.0)? as usize,
                hot_lines: a.num("hot-lines", 20.0)? as usize,
                contract,
                out: a.get("out").map(PathBuf::from).unwrap_or_else(run::default_out),
                budget_s: a.num("budget", 60.0)?,
                steady: !a.has("no-steady"),
                steady_cfg: SteadyCfg::default(),
                cpu_hz: a.num("hz", 250.0)? as u32,
                no_gpu: a.has("no-gpu"),
                steps_file: a.get("steps-file").map(PathBuf::from),
                hold_until: a.get("hold-until").map(PathBuf::from),
                hold_budget_s: a.num("hold-budget", 120.0)?,
                env_per_step: a.get("env-per-step").map(|v| v.parse::<u64>().map_err(|_| format!("--env-per-step: not an integer: {v}"))).transpose()?,
            };
            if !["trace", "deep"].contains(&o.mode.as_str()) { return Err(format!("--mode must be trace or deep, got {}", o.mode)); }
            let b = run::run(&o)?;
            output::save(&o.out, &b)?;
            emit(js, &summary_out(&b, &o.out), || format!("{}\nwritten to {}", output::report_md(&b), o.out.display()));
        }
        "attach" => {
            let pid = a.get("pid").ok_or("--pid required")?.parse::<u32>().map_err(|e| e.to_string())?;
            let out = a.get("out").map(PathBuf::from).unwrap_or_else(run::default_out);
            let secs = if a.get("budget").is_some() { a.num("budget", 10.0)? } else { a.num("secs", 10.0)? };
            let b = run::attach_with(pid, secs, &out, contract.as_deref(), a.num("hz", 250.0)? as u32, !a.has("no-steady"), &SteadyCfg::default())?;
            output::save(&out, &b)?;
            emit(js, &summary_out(&b, &out), || format!("{}\nwritten to {}", output::report_md(&b), out.display()));
        }
        "launch" => {
            let out = a.get("out").map(PathBuf::from).unwrap_or_else(run::default_out);
            let pid = run::launch(&a.tail, &out)?;
            let v = json!({"verdict": "info", "pid": pid, "out": out.display().to_string(), "next": format!("fta-prof attach --pid {pid} --secs 10")});
            emit(js, &v, || format!("launched pid {pid} (GPU trace dormant); profile a window with: fta-prof attach --pid {pid} --secs 10"));
        }
        "daemon" => {
            let mut o = fta_prof::daemon::Opts { cmd: a.tail.clone(), out: a.get("out").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(".fta-prof/daemon")), ..Default::default() };
            if let Some(p) = a.get("pid") { o.pid = Some(p.parse().map_err(|_| format!("--pid: {p}"))?); }
            o.budget_s = a.num("budget", 0.0)?;
            o.window_s = a.num("window", 1.0)?.max(0.1);
            o.overhead_pct = a.num("overhead", 1.0)?;
            o.threshold = a.num("threshold", 1.2)?;
            o.keep_windows = a.num("keep", 3.0)? as usize;
            let v = fta_prof::daemon::run(&o)?;
            emit(js, &v, || serde_json::to_string_pretty(&v).unwrap());
        }
        "trigger" => {
            let dir = PathBuf::from(a.pos.get(1).ok_or("trigger <daemon-dir> capture|stop")?);
            let v = fta_prof::daemon::trigger(&dir, a.pos.get(2).map(String::as_str).unwrap_or("capture"))?;
            emit(js, &v, || v.to_string());
        }
        "flame" => {
            let dir = PathBuf::from(a.pos.get(1).ok_or("flame <dir>")?);
            let s = output::load_session(&dir)?;
            let f = if a.has("gpu") { fta_prof::flame::folded_gpu(&s) } else { fta_prof::flame::folded_cpu(&s) };
            let (unit, file) = if a.has("gpu") { ("us", "flame-gpu.svg") } else { ("samples", "flame-cpu.svg") };
            std::fs::write(dir.join(file), fta_prof::flame::svg(&f, if a.has("gpu") { "GPU time" } else { "CPU samples" }, unit)).map_err(|e| e.to_string())?;
            let top = fta_prof::flame::top_paths(&f, a.num("top", 15.0)? as usize);
            let tree = fta_prof::flame::tree_text(&f, a.num("depth", 12.0)? as usize, a.num("min-pct", 1.0)?);
            let v = json!({"verdict": "info", "unit": unit, "total": f.values().sum::<u64>(), "svg": dir.join(file).display().to_string(),
                "top_paths": top.iter().map(|(p, n, pct)| json!({"stack": output::clip(p, 600), "weight": n, "pct": pct})).collect::<Vec<_>>(), "tree": output::clip(&tree, 12_000)});
            emit(js, &v, || format!("{tree}\ntop paths:\n{}\nsvg: {}", top.iter().map(|(p, n, pct)| format!("{pct:5.1}% {n:>8}  {p}")).collect::<Vec<_>>().join("\n"), dir.join(file).display()));
        }
        "roofline" => {
            let c = if a.has("measure") || a.has("force") { fta_prof::roofline::ensure(a.has("force"))? } else {
                match a.pos.get(1) { Some(d) => fta_prof::roofline::Ceilings::for_session(&output::load_session(Path::new(d))?), None => fta_prof::roofline::Ceilings::cached(&fta_prof::roofline::device_name()?).ok_or("no cached ceilings for this GPU; run `fta-prof roofline --measure`")? }
            };
            let pts = match a.pos.get(1) { Some(d) => bundle_from_dir(Path::new(d), contract.as_deref())?.analysis.roofline, None => vec![] };
            let v = json!({"verdict": "info", "ceilings": c, "kernels": pts});
            emit(js, &v, || serde_json::to_string_pretty(&v).unwrap());
        }
        "static" => {
            let p = a.pos.get(1).ok_or("static <binary>")?;
            let rep = fta_gpu_static::analyze_path(Path::new(p), &fta_gpu_static::Options::default())?;
            let mut s = fta_prof_model::Session::default();
            fta_gpu_static::collect(&[PathBuf::from(p)], &fta_gpu_static::Options::default(), &mut s)?;
            let ks: Vec<Value> = s.kernels.iter().map(|k| json!({"name": output::clip(&k.name, 160), "static": k.static_info})).collect();
            let flags: Vec<Value> = s.findings.iter().map(|f| json!({"id": f.id, "kernel": output::clip(&f.where_, 160), "evidence": f.evidence, "techniques": fta_prof::techniques::for_rule(&f.id)})).collect();
            let spills = s.kernels.iter().filter(|k| k.static_info.as_ref().is_some_and(|x| x.spill_load_b + x.spill_store_b > 0)).count();
            let v = json!({"verdict": if spills > 0 { "bottleneck" } else { "clean" }, "kernels_total": ks.len(), "kernels_with_spills": spills, "kernels": ks, "flags": flags, "cubins": rep.cubins.len()});
            emit(js, &v, || serde_json::to_string_pretty(&v).unwrap());
        }
        "report" => {
            let dir = PathBuf::from(a.pos.get(1).ok_or("report <dir>")?);
            let b = bundle_from_dir(&dir, contract.as_deref())?;
            output::save(&dir, &b)?;
            emit(js, &summary_out(&b, &dir), || output::report_md(&b));
        }
        "diff" => {
            let (da, db) = (a.pos.get(1).ok_or("diff <a> <b>")?, a.pos.get(2).ok_or("diff <a> <b>")?);
            let (ba, bb) = (bundle_from_dir(Path::new(da), None)?, bundle_from_dir(Path::new(db), None)?);
            let v = fta_prof::diff::diff(&ba, &bb, a.num("limit", 20.0)? as usize);
            emit(js, &v, || serde_json::to_string_pretty(&v).unwrap());
        }
        "whatif" => {
            let dir = PathBuf::from(a.pos.get(1).ok_or("whatif <dir> <scenario>")?);
            let sc = a.pos.get(2).ok_or("whatif <dir> <scenario>")?;
            let b = bundle_from_dir(&dir, contract.as_deref())?;
            let v = fta_prof::whatif::whatif(&b, sc)?;
            emit(js, &v, || serde_json::to_string_pretty(&v).unwrap());
        }
        "findings" => {
            let dir = PathBuf::from(a.pos.get(1).ok_or("findings <dir>")?);
            let s = output::load_session(&dir)?;
            let min = a.num("min-severity", 0.0)?;
            let fs: Vec<_> = s.findings.iter().filter(|f| f.severity >= min && a.get("id").is_none_or(|i| i == f.id)).collect();
            let v = json!({"verdict": if fs.iter().any(|f| f.severity >= 0.2) { "bottleneck" } else if fs.is_empty() { "clean" } else { "minor" }, "count": fs.len(), "findings": fs});
            emit(js, &v, || serde_json::to_string_pretty(&v).unwrap());
        }
        "merge" => {
            let dirs: Vec<&String> = a.pos.iter().skip(1).collect();
            if dirs.len() < 2 { return Err("merge <dir> <dir>...".into()); }
            let rs = dirs.iter().map(|d| fta_prof::ranks::load(Path::new(d))).collect::<Result<Vec<_>, _>>()?;
            let v = fta_prof::ranks::merge(&rs, a.num("warmup", 5.0)? as usize);
            emit(js, &v, || serde_json::to_string_pretty(&v).unwrap());
        }
        "query" => {
            let dir = PathBuf::from(a.pos.get(1).ok_or("query <dir> [sql]")?);
            let v = match a.pos.get(2) {
                Some(sql) => fta_prof::query::query_dir(&dir, sql)?,
                None => json!({"verdict": "info", "schema": fta_prof::query::schema(&fta_prof::query::open(&dir)?.0)}),
            };
            emit(js, &v, || {
                let Some(rows) = v["rows"].as_array() else { return serde_json::to_string_pretty(&v).unwrap() };
                let mut t = v["columns"].as_array().unwrap().iter().map(|c| c.as_str().unwrap_or("").to_string()).collect::<Vec<_>>().join("\t");
                for r in rows { t.push('\n'); t.push_str(&r.as_array().unwrap().iter().map(|x| x.as_str().map(|s| output::clip(s, 80)).unwrap_or_else(|| x.to_string())).collect::<Vec<_>>().join("\t")); }
                format!("{t}\n({} matched of {} rows, {:.2} ms query, store cache {})", v["matched"], v["scanned"], v["store"]["query_ms"].as_f64().unwrap_or(0.0), v["store"]["cache_hit"])
            });
        }
        "otlp" => {
            let dir = PathBuf::from(a.pos.get(1).ok_or("otlp <dir>")?);
            let b = bundle_from_dir(&dir, None)?;
            let wall = std::fs::metadata(dir.join("session.json")).or_else(|_| std::fs::metadata(dir.join("session.bin"))).and_then(|m| m.modified()).ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos() as u64).unwrap_or_else(fta_prof::otlp::unix_now_ns);
            let e = fta_prof::otlp::encode(&b, wall);
            let file = dir.join("profiles.otlp.pb");
            std::fs::write(&file, &e.bytes).map_err(|x| x.to_string())?;
            let sent = match a.get("endpoint") { Some(u) => Some(fta_prof::otlp::post(u, &e.bytes)?), None => None };
            let v = json!({"verdict": "info", "file": file.display().to_string(), "bytes": e.bytes.len(), "cpu_samples": e.cpu_samples, "gpu_samples": e.gpu_samples, "stacks": e.stacks, "locations": e.locations, "strings": e.strings, "sent": sent});
            emit(js, &v, || serde_json::to_string_pretty(&v).unwrap());
        }
        "check" => {
            let o = fta_prof::check::Opts {
                cmd: a.tail.clone(), tool: a.get("tool").unwrap_or("memcheck").into(), kernel: a.get("kernel").map(String::from),
                max_launches: a.num("max-launches", 0.0)? as u64, budget_s: a.num("budget", 0.0)?, timeout_s: a.num("timeout", 600.0)?,
                out: a.get("out").map(PathBuf::from).unwrap_or_else(run::default_out),
            };
            let v = fta_prof::check::run(&o)?;
            emit(js, &v, || {
                let mut t = format!("{} ({}): {} error site(s), {} launches checked, {:.1} s\n", v["verdict"].as_str().unwrap_or(""), v["tool"], v["errors"], v["launches_checked"], v["wall_s"].as_f64().unwrap_or(0.0));
                for f in v["findings"].as_array().into_iter().flatten() { t.push_str(&format!("- {} at {}\n  {}\n  fix: {}\n", f["id"].as_str().unwrap_or(""), f["where_"].as_str().unwrap_or(""), f["evidence"].as_str().unwrap_or(""), f["action"].as_str().unwrap_or(""))); }
                t.push_str(&format!("written to {}", o.out.join("check.json").display()));
                t
            });
        }
        "symbolize" => {
            let bin = PathBuf::from(a.pos.get(1).ok_or("symbolize <binary> <addrs>")?);
            let list = a.pos.get(2).ok_or("symbolize <binary> <addrs>")?;
            let mut s = fta_prof::symbolize::Symbolizer::new();
            let t = std::time::Instant::now();
            let mut out = vec![];
            let (plain, func): (Vec<&str>, Vec<&str>) = list.split(',').map(str::trim).filter(|x| !x.is_empty()).partition(|x| !x.contains('+'));
            let addrs: Vec<u64> = plain.iter().map(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).map_err(|_| format!("bad address {x}"))).collect::<Result<_, _>>()?;
            for (x, r) in plain.iter().zip(s.resolve(&bin, &addrs)) { out.push(json!({"addr": x, "func": r.func, "file": r.file, "line": r.line})); }
            for x in func {
                let (f, off) = x.rsplit_once('+').unwrap();
                let off = if let Some(h) = off.strip_prefix("0x") { u64::from_str_radix(h, 16) } else { off.parse() }.map_err(|_| format!("bad offset {off}"))?;
                let r = s.resolve_in_function(&bin, f, off);
                out.push(json!({"addr": x, "func": r.func, "file": r.file, "line": r.line}));
            }
            let v = json!({"verdict": "info", "format": s.tables(&bin).map(|t| t.format.clone()), "symbols": out, "stats": s.stats, "ms": t.elapsed().as_secs_f64() * 1e3});
            emit(js, &v, || serde_json::to_string_pretty(&v).unwrap());
        }
        "mcp" => fta_prof::mcp::serve(),
        _ => return Err(USAGE.into()),
    }
    Ok(())
}
