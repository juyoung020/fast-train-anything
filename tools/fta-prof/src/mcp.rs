use serde_json::{json, Value as J};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

pub const BUDGET: usize = 32 * 1024;
const PROTOCOL: &str = "2025-06-18";

type P = (&'static str, &'static str, &'static str, bool, bool);
pub struct Tool {
    pub name: &'static str,
    pub sub: &'static [&'static str],
    pub desc: &'static str,
    pub read_only: bool,
    pub params: &'static [P],
}

pub const TOOLS: &[Tool] = &[
    Tool { name: "fta_prof_run", sub: &["run"], desc: "Use when you need the measured profile of a command (CPU+GPU); try reading the last profile summary first if nothing changed. CUPTI trace via injection, NVML, CPU stack sampling; stops at steady state (step-time CV < 2% over 20 steps) or the budget (default 60 s). Returns summary.json (<= 8 KB): findings with severity (fraction of step time) and ontology technique ids, idle gaps with host activity. mode=deep adds counter replay, hot PCs and stage-share findings (deep/metrics.json; map them to SASS with fta_prof_disasm).", read_only: false,
        params: &[("command", "array", "command and args, e.g. [\"python\",\"train.py\"]", true, false), ("mode", "string", "trace (default) | deep (counter replay on top-K kernels)", false, false), ("kernel", "string", "regex of kernels for deep mode", false, false), ("top_k", "integer", "deep mode: kernels by time (default 3)", false, false), ("skip_launches", "integer", "deep mode: launches of each picked kernel left unprofiled first, so init / cold-cache launches are not the measured ones (default 0)", false, false), ("hot_pcs", "integer", "deep mode: hot instructions kept per kernel (default 32)", false, false), ("hot_lines", "integer", "deep mode: source lines kept per kernel, all PC samples summed per file:line (default 20)", false, false), ("contract", "string", "native/contract.yaml for contract SOL", false, false), ("out", "string", "output dir (default .fta-prof/<run>)", false, false), ("budget", "number", "wall-clock seconds for the whole run (default 60)", false, false), ("no_steady", "boolean", "do not stop at steady state", false, false), ("steps_file", "string", "file the target appends one line per finished step to (drives steady stop and steps/s)", false, false), ("hold_until", "string", "recording phase: do not measure or stop until this file exists; the budget starts after it", false, false), ("hold_budget", "number", "max seconds of the recording phase (default 120)", false, false), ("env_per_step", "integer", "env steps per training step (summary env_per_s)", false, false)] },
    Tool { name: "fta_prof_diff", sub: &["diff"], desc: "Use when comparing two measurements for a significant change; try the judge verdict first. Step time with significance (Mann-Whitney U + bootstrap CI: faster / slower / indistinguishable), per-kernel and per-NVTX-range time per step, findings fixed/new.", read_only: true, params: &[("a", "string", "baseline dir", true, true), ("b", "string", "candidate dir", true, true), ("limit", "integer", "rows (default 20)", false, false)] },
    Tool { name: "fta_prof_whatif", sub: &["whatif"], desc: "Use when ranking candidate repairs by predicted gain; try tfa_sol gap rows first. Replays the CPU+GPU dependency DAG of the measured steps (<1 s): kernel:<regex>:<scale>, api:<regex>:<scale>, cpu:<scale>, memcpy:<scale>, remove:gpu-idle, remove:sync, remove:memcpy, finding:<id>.", read_only: true, params: &[("dir", "string", "profile dir", true, true), ("scenario", "string", "e.g. kernel:gemm:0.5", true, true)] },
    Tool { name: "fta_prof_roofline", sub: &["roofline"], desc: "Use when a kernel's bound type is unclear; try tfa_sol per-kernel rows first. Hierarchical roofline (L1/L2/DRAM + FP32) of a profile dir against measured ceilings (cached per GPU; measure=true probes now, ~1 s of GPU time).", read_only: false,
        params: &[("dir", "string", "profile dir (optional)", false, true), ("measure", "boolean", "measure ceilings if not cached", false, false), ("force", "boolean", "re-measure ceilings", false, false)] },
    Tool { name: "fta_prof_query", sub: &["query"], desc: "Use when a profile is recorded and a specific kernel or range is needed; try the fta_prof_run summary first. SQL-like query over the columnar event store (tables gpu, cpu, kernels, device, findings): SELECT col|count(*)|sum|avg|min|max|p50|p90|p99(col) [AS n] FROM t [WHERE ...] [GROUP BY ...] [ORDER BY out_col DESC] [LIMIT n]. Without sql returns the schema.", read_only: false,
        params: &[("dir", "string", "profile dir", true, true), ("sql", "string", "e.g. SELECT name, count(*), sum(dur_us) AS t FROM gpu WHERE kind = 'kernel' GROUP BY name ORDER BY t DESC LIMIT 10", false, true)] },
    Tool { name: "fta_prof_check", sub: &["check"], desc: "Use when judge says Diagnose, verify fails nondeterministically, or a NaN/Inf appears; try tfa verify --module first. Compute Sanitizer API checks: memcheck (out-of-bounds / freed / misaligned global access), initcheck (uninitialized global reads), racecheck (shared-memory RAW/WAR/WAW hazards and global-memory races between blocks of one launch), synccheck (divergent or skipped __syncthreads), nan (first kernel + buffer + index that wrote a NaN/Inf). Errors come with kernel, source line (-lineinfo builds), block/thread and hit count.", read_only: false,
        params: &[("command", "array", "command and args", true, false), ("tool", "string", "memcheck (default) | initcheck | racecheck | synccheck | nan | comma list | all (= memcheck,initcheck,racecheck,synccheck)", false, false), ("dtype", "string", "nan: element type of scanned buffers, auto (from store widths) | f32 | f64 | f16 | bf16", false, false), ("nan_scan_all", "boolean", "nan: scan every device allocation after each launch instead of the written ranges", false, false), ("kernel", "string", "regex of kernels to check", false, false), ("max_launches", "integer", "checked launches per kernel name (default 0 = all)", false, false), ("budget", "number", "seconds of checking after the first checked launch (default 0 = no limit)", false, false), ("timeout", "number", "kill the target after this many seconds (default 600)", false, false), ("out", "string", "output dir", false, false)] },
    Tool { name: "fta_prof_disasm", sub: &["disasm"], desc: "Use when a deep run named a hot kernel and you need the instruction-level why (long scoreboard, shared-memory bank conflicts, fp64, local memory LDL/STL, spills); try the fta_prof_run deep findings first. SASS via nvdisasm/cuobjdump with per-kernel static info (registers, spills, stack, shared memory), hot PCs from a deep run mapped onto SASS lines with stall reasons, the producing load and a cause, summary per kernel.", read_only: true,
        params: &[("binary", "string", "exe / dll / so / cubin (optional with from)", false, true), ("kernel", "string", "regex of kernels", false, false), ("from", "string", "profile dir of a deep run (or its deep/ dir)", false, false), ("top", "integer", "hot instructions per kernel (default 10)", false, false), ("sm", "integer", "target SM, e.g. 120 (default: the run's GPU or newest cubin)", false, false), ("listing", "boolean", "include the annotated SASS listing", false, false)] },
];

fn schema(t: &Tool) -> J {
    let mut props = serde_json::Map::new();
    let mut req = vec![];
    props.insert("path".into(), json!({"type": "string", "description": "working directory (default: server cwd)"}));
    for (n, ty, d, r, _) in t.params {
        let mut s = json!({"type": ty, "description": d});
        if *ty == "array" { s["items"] = json!({"type": "string"}); }
        props.insert(n.to_string(), s);
        if *r { req.push(n.to_string()); }
    }
    json!({"type": "object", "properties": props, "required": req})
}

pub fn tools_list() -> J {
    J::Array(TOOLS.iter().map(|t| json!({"name": t.name, "description": t.desc, "inputSchema": schema(t),
        "annotations": {"readOnlyHint": t.read_only, "destructiveHint": false, "idempotentHint": t.read_only, "openWorldHint": false}}))
        .chain(std::iter::once(json!({"name": "fta_prof_result", "description": "Page through a result larger than 32 KB: result_id, optional JSON pointer, byte offset/limit.",
            "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "result_id": {"type": "string"}, "pointer": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, "required": ["result_id"]},
            "annotations": {"readOnlyHint": true, "destructiveHint": false}}))).collect())
}

pub fn argv(t: &Tool, args: &J) -> Result<Vec<String>, String> {
    let mut v: Vec<String> = vec!["--json".into()];
    v.extend(t.sub.iter().map(|s| s.to_string()));
    let mut tail = vec![];
    let as_s = |x: &J| x.as_str().map(String::from).unwrap_or_else(|| x.to_string());
    for (n, ty, _, req, pos) in t.params {
        let val = &args[*n];
        if val.is_null() {
            if *req { return Err(format!("missing required argument `{n}`")); }
            continue;
        }
        let flag = format!("--{}", n.replace('_', "-"));
        if *pos { v.push(as_s(val)); }
        else if *n == "command" { tail = val.as_array().ok_or("`command` must be an array")?.iter().map(as_s).collect(); }
        else if *ty == "boolean" { if val.as_bool() == Some(true) { v.push(flag); } }
        else { v.push(flag); v.push(as_s(val)); }
    }
    if !tail.is_empty() { v.push("--".into()); v.extend(tail); }
    Ok(v)
}

fn results_dir(p: &Path) -> PathBuf { p.join(".fta-prof").join("results") }

pub fn deliver(project: &Path, value: J) -> J {
    let s = value.to_string();
    if s.len() <= BUDGET { return value; }
    let id = format!("r{}-{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0), s.len());
    let _ = std::fs::create_dir_all(results_dir(project));
    let _ = std::fs::write(results_dir(project).join(format!("{id}.json")), &s);
    let mut summary = serde_json::Map::new();
    if let Some(o) = value.as_object() {
        for (k, x) in o {
            let xs = x.to_string();
            summary.insert(k.clone(), if xs.len() <= 512 { x.clone() } else { json!(format!("<{} bytes, page with fta_prof_result pointer /{k}>", xs.len())) });
        }
    }
    summary.insert("delivery".into(), json!({"result_id": id, "bytes": s.len(), "budget": BUDGET, "how": "call fta_prof_result {result_id, pointer?, offset?, limit?}"}));
    J::Object(summary)
}

pub fn result_page(project: &Path, id: &str, pointer: Option<&str>, offset: usize, limit: usize) -> Result<J, String> {
    if !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') { return Err("bad result_id".into()); }
    let v: J = serde_json::from_slice(&std::fs::read(results_dir(project).join(format!("{id}.json"))).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let sub = match pointer { Some(p) if !p.is_empty() => v.pointer(p).cloned().ok_or(format!("pointer {p} not found"))?, _ => v };
    let s = serde_json::to_string_pretty(&sub).unwrap();
    let lim = limit.clamp(1, BUDGET);
    let mut a = offset.min(s.len());
    while !s.is_char_boundary(a) { a -= 1; }
    let mut b = (a + lim).min(s.len());
    while !s.is_char_boundary(b) { b -= 1; }
    Ok(json!({"result_id": id, "offset": a, "next_offset": if b < s.len() { json!(b) } else { J::Null }, "total_bytes": s.len(), "chunk": &s[a..b]}))
}

fn call_tool(name: &str, args: &J) -> J {
    let project = args["path"].as_str().map(PathBuf::from).unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
    let fail = |e: String| json!({"isError": true, "content": [{"type": "text", "text": e}], "structuredContent": {"verdict": "fail", "error": e}});
    if name == "fta_prof_result" {
        return match result_page(&project, args["result_id"].as_str().unwrap_or(""), args["pointer"].as_str(), args["offset"].as_u64().unwrap_or(0) as usize, args["limit"].as_u64().unwrap_or(BUDGET as u64) as usize) {
            Ok(v) => json!({"content": [{"type": "text", "text": v["chunk"].as_str().unwrap_or("")}], "structuredContent": v}),
            Err(e) => fail(e),
        };
    }
    let Some(t) = TOOLS.iter().find(|t| t.name == name) else { return fail(format!("unknown tool {name}")) };
    let av = match argv(t, args) { Ok(v) => v, Err(e) => return fail(e) };
    let out = std::process::Command::new(std::env::current_exe().unwrap_or_default()).args(&av).current_dir(&project).stdin(std::process::Stdio::null()).output();
    let (code, stdout, stderr) = match out {
        Ok(o) => (o.status.code().unwrap_or(1), String::from_utf8_lossy(&o.stdout).to_string(), String::from_utf8_lossy(&o.stderr).to_string()),
        Err(e) => (1, String::new(), e.to_string()),
    };
    let mut v: J = serde_json::from_str(stdout.trim()).unwrap_or_else(|_| json!({"output": stdout.trim(), "stderr": crate::output::clip(&stderr, 4000)}));
    if !v.is_object() { v = json!({"output": v}); }
    let failed = code != 0 || v["verdict"] == "fail";
    if v.get("verdict").is_none() { v["verdict"] = json!(if failed { "fail" } else { "info" }); }
    if failed && v.get("error").is_none() && !stderr.trim().is_empty() { v["error"] = json!(crate::output::clip(stderr.trim(), 4000)); }
    let v = deliver(&project, v);
    let mut r = json!({"content": [{"type": "text", "text": v.to_string()}], "structuredContent": v});
    if failed { r["isError"] = json!(true); }
    r
}

pub fn handle(req: &J) -> Option<J> {
    let id = req.get("id").cloned();
    let method = req["method"].as_str().unwrap_or("");
    let params = &req["params"];
    let result: Result<J, (i64, String)> = match method {
        "initialize" => Ok(json!({"protocolVersion": params["protocolVersion"].as_str().unwrap_or(PROTOCOL),
            "capabilities": {"tools": {"listChanged": false}}, "serverInfo": {"name": "fta-prof", "version": env!("CARGO_PKG_VERSION")},
            "instructions": "fta-prof: CPU+GPU profiler. fta_prof_run -- <cmd> (bounded by budget, auto-stops at steady state) -> read findings (severity = fraction of step time, techniques = ontology ids) -> change code -> fta_prof_run again -> fta_prof_diff a b."})),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({"tools": tools_list()})),
        "tools/call" => Ok(call_tool(params["name"].as_str().unwrap_or(""), &params.get("arguments").cloned().unwrap_or(json!({})))),
        m if m.starts_with("notifications/") => return None,
        _ => Err((-32601, format!("method not found: {method}"))),
    };
    let id = id?;
    Some(match result {
        Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
        Err((c, m)) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": c, "message": m}}),
    })
}

pub fn serve() {
    let mut out = std::io::stdout();
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() { continue; }
        let resp = match serde_json::from_str::<J>(&line) {
            Ok(req) => handle(&req),
            Err(e) => Some(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": e.to_string()}})),
        };
        if let Some(r) = resp { let _ = writeln!(out, "{r}"); let _ = out.flush(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn argv_mapping() {
        let t = TOOLS.iter().find(|t| t.name == "fta_prof_run").unwrap();
        let a = argv(t, &json!({"command": ["python", "x.py"], "budget": 30, "no_steady": true})).unwrap();
        assert_eq!(a, vec!["--json", "run", "--budget", "30", "--no-steady", "--", "python", "x.py"]);
        let f = TOOLS.iter().find(|t| t.name == "fta_prof_diff").unwrap();
        assert_eq!(argv(f, &json!({"a": "x", "b": "y", "limit": 5})).unwrap(), vec!["--json", "diff", "x", "y", "--limit", "5"]);
        let d = TOOLS.iter().find(|t| t.name == "fta_prof_disasm").unwrap();
        assert_eq!(argv(d, &json!({"binary": "k.cubin", "from": "run", "listing": true})).unwrap(), vec!["--json", "disasm", "k.cubin", "--from", "run", "--listing"]);
        assert!(argv(t, &json!({})).is_err());
    }
    #[test]
    fn pruned_tool_list() {
        let names: Vec<&str> = TOOLS.iter().map(|t| t.name).collect();
        assert_eq!(names, ["fta_prof_run", "fta_prof_diff", "fta_prof_whatif", "fta_prof_roofline", "fta_prof_query", "fta_prof_check", "fta_prof_disasm"]);
        assert!(TOOLS.iter().all(|t| t.desc.starts_with("Use when ")));
    }
    #[test]
    fn list_and_paging() {
        let r = handle(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})).unwrap();
        assert_eq!(r["result"]["tools"].as_array().unwrap().len(), TOOLS.len() + 1);
        let dir = std::env::temp_dir().join(format!("fta-prof-mcp-{}", std::process::id()));
        let big = json!({"verdict": "info", "rows": (0..5000).map(|i| format!("row {i}")).collect::<Vec<_>>()});
        let d = deliver(&dir, big);
        let id = d["delivery"]["result_id"].as_str().unwrap().to_string();
        let p = result_page(&dir, &id, Some("/rows"), 0, 1000).unwrap();
        assert!(p["next_offset"].is_number());
        let _ = std::fs::remove_dir_all(dir);
    }
}
