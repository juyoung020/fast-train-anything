//! `fta-prof check`: correctness checking (memcheck / initcheck / racecheck) of a CUDA program through our
//! own Compute Sanitizer API library (`fta_sanitizer` — tools/fta-sanitizer), then post-hoc source lines
//! for every error site from the kernels' cubins (`symbolize`, DWARF `.debug_line`; build with `-lineinfo`).
//! Writes `<out>/check.json` and returns findings (`check-<kind>`).
use crate::symbolize::Symbolizer;
use fta_prof_model::Finding;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

pub struct Opts {
    pub cmd: Vec<String>,
    pub tool: String,
    pub kernel: Option<String>,
    pub max_launches: u64,
    pub budget_s: f64,
    pub timeout_s: f64,
    pub out: PathBuf,
}

fn lib_path() -> Result<PathBuf, String> {
    const HOW: &str = "sanitizer library not built: run `cargo build --release -p fta-sanitizer` (tools/) or set FTA_SANITIZER_LIB";
    if let Ok(p) = std::env::var("FTA_SANITIZER_LIB") {
        let p = PathBuf::from(p);
        return if p.exists() { Ok(p) } else { Err(format!("{HOW} ({} does not exist)", p.display())) };
    }
    let name = if cfg!(windows) { "fta_sanitizer.dll" } else { "libfta_sanitizer.so" };
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    for d in exe.ancestors().skip(1).take(3) { let p = d.join(name); if p.exists() { return Ok(p); } }
    Err(format!("{HOW} ({name} not found next to fta-prof)"))
}

const KIND_HELP: &[(&str, &str, &str)] = &[
    ("oob-global", "out-of-bounds or freed global memory access", "fix the index / bounds check; the access is outside every live allocation"),
    ("misaligned", "misaligned global access", "align the address to the access size (vector loads need 8/16-byte alignment)"),
    ("uninit-read", "read of device memory that was never written", "initialize the buffer (cudaMemset / a producer kernel) before reading it"),
    ("race-raw", "shared-memory read-after-write hazard", "insert __syncthreads() (or __syncwarp inside a warp) between the write and the read"),
    ("race-war", "shared-memory write-after-read hazard", "insert __syncthreads() before overwriting data other threads still read"),
    ("race-waw", "shared-memory write-after-write hazard", "make one thread write, or order the writes with __syncthreads()"),
];

/// Add `file:line` / `function` to each error from the saved cubins.
pub fn symbolize_report(rep: &mut Value, sym: &mut Symbolizer) {
    let mods: Vec<(u64, String)> = rep["modules"].as_array().map(|a| a.iter().filter_map(|m| Some((m["module"].as_u64()?, m["cubin"].as_str()?.to_string()))).collect()).unwrap_or_default();
    if let Some(errs) = rep["errors"].as_array_mut() {
        for e in errs {
            let (Some(m), Some(k), Some(off)) = (e["module"].as_u64(), e["kernel"].as_str().map(String::from), e["func_offset"].as_u64()) else { continue };
            let Some((_, cubin)) = mods.iter().find(|x| x.0 == m) else { continue };
            let s = sym.resolve_in_function(Path::new(cubin), &k, off);
            e["kernel_demangled"] = json!(fta_prof_model::demangle::demangle(&k));
            if let (Some(f), Some(l)) = (s.file, s.line) { e["source"] = json!(format!("{f}:{l}")); }
        }
    }
}

pub fn findings(rep: &Value) -> Vec<Finding> {
    let mut v = vec![];
    for e in rep["errors"].as_array().into_iter().flatten() {
        let kind = e["kind"].as_str().unwrap_or("?");
        let (_, what, action) = KIND_HELP.iter().find(|k| k.0 == kind).copied().unwrap_or((kind, kind, "fix the access"));
        let kernel = e["kernel_demangled"].as_str().or(e["kernel"].as_str()).unwrap_or("?");
        let at = e["source"].as_str().map(String::from).unwrap_or_else(|| format!("{kernel}+{}", e["func_offset"]));
        let mut ev = format!("{what}: {} of {} B at {} by block {} thread {}, {} hit(s)", e["access"].as_str().unwrap_or(""), e["size"], e["address"].as_str().unwrap_or(""), e["block"], e["thread"], e["count"]);
        if let Some(o) = e["other_thread"].as_u64() { ev.push_str(&format!("; conflicting thread {o} of the same block")); }
        if let Some(a) = e["alloc"].as_object() { ev.push_str(&format!("; nearest allocation {} ({} B, {}), offset {}", a["start"].as_str().unwrap_or(""), a["size"], a["kind"].as_str().unwrap_or(""), a["offset"])); }
        v.push(Finding { id: format!("check-{kind}"), severity: 1.0, where_: format!("{kernel} @ {at}"), evidence: ev, techniques: vec![], confidence: 0.95, expected_gain: 0.0, action: action.into() });
    }
    v
}

pub fn run(o: &Opts) -> Result<Value, String> {
    if o.cmd.is_empty() { return Err("check needs a command after --".into()); }
    let lib = lib_path()?;
    std::fs::create_dir_all(&o.out).map_err(|e| e.to_string())?;
    let rep_path = o.out.join("sanitizer.json");
    let _ = std::fs::remove_file(&rep_path);
    let mut c = Command::new(&o.cmd[0]);
    c.args(&o.cmd[1..]).env("CUDA_INJECTION64_PATH", &lib).env("FTA_SAN_TOOL", &o.tool).env("FTA_SAN_OUT", &rep_path)
        .env("FTA_SAN_MAX_LAUNCHES", o.max_launches.to_string()).env("FTA_SAN_BUDGET_S", o.budget_s.to_string());
    if let Some(k) = &o.kernel { c.env("FTA_SAN_KERNEL", k); }
    let log = std::fs::File::create(o.out.join("target.log")).map_err(|e| e.to_string())?;
    c.stdout(log.try_clone().map_err(|e| e.to_string())?).stderr(log);
    let t = Instant::now();
    let mut child = c.spawn().map_err(|e| format!("{}: {e}", o.cmd[0]))?;
    let mut timed_out = false;
    let status = loop {
        if let Some(s) = child.try_wait().map_err(|e| e.to_string())? { break Some(s); }
        if o.timeout_s > 0.0 && t.elapsed().as_secs_f64() > o.timeout_s { let _ = child.kill(); timed_out = true; break child.wait().ok(); }
        std::thread::sleep(Duration::from_millis(20));
    };
    let wall = t.elapsed().as_secs_f64();
    let txt = std::fs::read_to_string(&rep_path).map_err(|e| format!("no report from the sanitizer library ({}): {e}", rep_path.display()))?;
    let mut rep: Value = serde_json::from_str(&txt).map_err(|e| e.to_string())?;
    if rep.get("tool").is_none() { return Err(format!("sanitizer library did not start (empty report); stderr of the target has the reason")); }
    let mut sym = Symbolizer::new();
    let ts = Instant::now();
    symbolize_report(&mut rep, &mut sym);
    let fs = findings(&rep);
    let n = fs.len();
    let v = json!({
        "verdict": if n > 0 { "bottleneck" } else { "clean" }, "errors": n, "findings": fs,
        "tool": rep["tool"], "exit_code": status.and_then(|s| s.code()), "timed_out": timed_out, "wall_s": wall,
        "launches_checked": rep["launches_checked"], "launches_unchecked": rep["launches_unchecked"], "budget_stop": rep["budget_stop"],
        "symbolize_ms": ts.elapsed().as_secs_f64() * 1e3, "report": rep,
    });
    std::fs::write(o.out.join("check.json"), serde_json::to_vec_pretty(&v).unwrap_or_default()).map_err(|e| e.to_string())?;
    Ok(v)
}
