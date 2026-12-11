use fta_prof::{output, run, steady::SteadyCfg};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const USAGE: &str = "fta-prof — CPU+GPU profiler
usage:
  fta-prof [--json] run [--mode trace|deep] [--kernel <regex>] [--top-k 3] [--deep-budget 20] [--contract contract.yaml]
                        [--out <dir>] [--budget 60] [--no-steady] [--hz 250] [--no-gpu] -- <cmd...>
  fta-prof [--json] launch [--out <dir>] -- <cmd...>        (start with dormant GPU trace; attach later)
  fta-prof [--json] attach --pid <pid> [--secs 10] [--out <dir>] [--contract c.yaml]
  fta-prof [--json] static <binary>
  fta-prof [--json] report <dir> [--contract c.yaml]
  fta-prof [--json] diff <dirA> <dirB> [--limit 20]
  fta-prof [--json] findings <dir> [--min-severity 0.05] [--id <rule>]
  fta-prof [--json] whatif <dir> <kernel:<regex>:<scale> | remove:gpu-idle | remove:sync | remove:memcpy | finding:<id>>
  fta-prof mcp";

struct Args { pos: Vec<String>, flags: Vec<(String, Option<String>)>, tail: Vec<String> }
const BOOL_FLAGS: &[&str] = &["no-steady", "no-gpu", "json"];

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
                contract,
                out: a.get("out").map(PathBuf::from).unwrap_or_else(run::default_out),
                budget_s: a.num("budget", 60.0)?,
                steady: !a.has("no-steady"),
                steady_cfg: SteadyCfg::default(),
                cpu_hz: a.num("hz", 250.0)? as u32,
                no_gpu: a.has("no-gpu"),
            };
            if !["trace", "deep"].contains(&o.mode.as_str()) { return Err(format!("--mode must be trace or deep, got {}", o.mode)); }
            let b = run::run(&o)?;
            output::save(&o.out, &b)?;
            emit(js, &summary_out(&b, &o.out), || format!("{}\nwritten to {}", output::report_md(&b), o.out.display()));
        }
        "attach" => {
            let pid = a.get("pid").ok_or("--pid required")?.parse::<u32>().map_err(|e| e.to_string())?;
            let out = a.get("out").map(PathBuf::from).unwrap_or_else(run::default_out);
            let b = run::attach(pid, a.num("secs", 10.0)?, &out, contract.as_deref(), a.num("hz", 250.0)? as u32)?;
            output::save(&out, &b)?;
            emit(js, &summary_out(&b, &out), || format!("{}\nwritten to {}", output::report_md(&b), out.display()));
        }
        "launch" => {
            let out = a.get("out").map(PathBuf::from).unwrap_or_else(run::default_out);
            let pid = run::launch(&a.tail, &out)?;
            let v = json!({"verdict": "info", "pid": pid, "out": out.display().to_string(), "next": format!("fta-prof attach --pid {pid} --secs 10")});
            emit(js, &v, || format!("launched pid {pid} (GPU trace dormant); profile a window with: fta-prof attach --pid {pid} --secs 10"));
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
        "mcp" => fta_prof::mcp::serve(),
        _ => return Err(USAGE.into()),
    }
    Ok(())
}
