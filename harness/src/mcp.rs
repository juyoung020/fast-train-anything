use crate::util::*;
use serde_json::{json, Value as J};
use std::io::{BufRead, Write};
use std::path::Path;

pub const BUDGET: usize = 32 * 1024;
const PROTOCOL: &str = "2025-06-18";

type P = (&'static str, &'static str, &'static str, bool, bool);
pub struct Tool {
    pub name: &'static str,
    pub sub: &'static [&'static str],
    pub read_only: bool,
    pub destructive: bool,
    pub params: &'static [P],
}

pub const TOOLS: &[Tool] = &[
    Tool { name: "tfa_go", sub: &["go"], read_only: false, destructive: false, params: &[("entry", "string", "reference training command", false, false), ("cpu", "boolean", "CPU path", false, false), ("agents", "string", "claude | stub:<dir>", false, false), ("max_parallel", "integer", "", false, false), ("max_repairs", "integer", "", false, false), ("speed_repairs", "integer", "", false, false)] },
    Tool { name: "tfa_doctor", sub: &["doctor"], read_only: true, destructive: false, params: &[] },
    Tool { name: "tfa_onto_search", sub: &["onto", "search"], read_only: true, destructive: false, params: &[("query", "string", "what you are looking for, any language, e.g. \"overlap H2D copies with compute\" or a technique id", true, true), ("k", "integer", "hits (default 5)", false, false), ("kind", "string", "technique | evidence | card (default all)", false, false), ("include_inactive", "boolean", "also show none/v2 placements", false, false)] },
    Tool { name: "tfa_explain", sub: &["explain"], read_only: true, destructive: false, params: &[("technique", "string", "technique id", true, true)] },
    Tool { name: "tfa_card", sub: &["card"], read_only: true, destructive: false, params: &[("name", "string", "module: sim|obs|policy|algo|runner|datapath|verify|v2|none", true, true), ("all", "boolean", "print the whole card", false, false)] },
    Tool { name: "tfa_job_start", sub: &["job", "start"], read_only: false, destructive: false, params: &[("name", "string", "job name (letters, digits, - _ .), e.g. l4", true, true), ("command", "array", "command and args", true, false), ("timeout", "number", "kill after this many seconds", false, false)] },
    Tool { name: "tfa_job_status", sub: &["job", "status"], read_only: true, destructive: false, params: &[("name", "string", "job name (omit to list)", false, true)] },
    Tool { name: "tfa_job_stop", sub: &["job", "stop"], read_only: false, destructive: true, params: &[("name", "string", "job name", true, true)] },
    Tool { name: "tfa_baseline", sub: &["baseline"], read_only: false, destructive: false, params: &[("entry", "string", "reference training command, e.g. \"python train.py\"", true, false), ("k", "integer", "recorded training steps (default 64)", false, false), ("budget", "number", "measurement seconds (default 60)", false, false), ("hold_budget", "number", "max recording seconds (default 120)", false, false), ("env_per_step", "integer", "env steps per training step (default from spec)", false, false), ("heldout_seeds", "integer", "held-out seeds (default 2)", false, false), ("lowp", "string", "f32 | bf16 | f16 (default one step below the reference)", false, false)] },
    Tool { name: "tfa_sol", sub: &["sol"], read_only: false, destructive: false, params: &[("spec", "string", "spec.yaml (default .tfa/baseline/spec.yaml)", false, false), ("contract", "string", "contract.yaml", false, false), ("gpu", "string", "auto or a GPU name", false, false)] },
    Tool { name: "tfa_spec_ask", sub: &["spec", "ask"], read_only: false, destructive: false, params: &[("question", "string", "the question", true, true), ("module", "string", "asking module", false, false), ("wait", "number", "seconds to wait for the answer", false, false)] },
    Tool { name: "tfa_contract_check", sub: &["contract", "check"], read_only: true, destructive: false, params: &[("contract", "string", "contract path (default native/contract.yaml)", false, true)] },
    Tool { name: "tfa_native_new", sub: &["native", "new"], read_only: false, destructive: false, params: &[("spec", "string", "", false, false), ("contract", "string", "", false, false), ("out", "string", "default native", false, false), ("force", "boolean", "overwrite generated files", false, false), ("worktrees", "boolean", "one worktree per module with slots under .tfa/wt (no reference)", false, false)] },
    Tool { name: "tfa_native_lint", sub: &["native", "lint"], read_only: true, destructive: false, params: &[("dir", "string", "default native", false, false), ("only", "array", "restrict to these files/dirs", false, false)] },
    Tool { name: "tfa_card_audit", sub: &["card", "audit"], read_only: false, destructive: false, params: &[("prof", "string", "fta-prof dir (default .tfa/final/prof)", false, false), ("min_severity", "number", "default 0.02", false, false)] },
    Tool { name: "tfa_verify", sub: &["verify"], read_only: false, destructive: false, params: &[("stage", "boolean", "only stage verify_in/", false, false), ("layers", "string", "L1,L2,L3", false, false), ("module", "string", "only this module's L1 cases", false, false), ("case", "string", "only this case", false, false), ("fast", "boolean", "deterministic sample", false, false), ("replay", "string", "modules to replace by recorded tensors (comma list)", false, false), ("run", "string", "native binary to run with --fta-verify first", false, false), ("flags_off", "string", "FTA_OFF for run", false, false), ("determinism", "boolean", "run L1/L2 twice and with a second launch shape; require bitwise-equal outputs", false, false)] },
    Tool { name: "tfa_kbench", sub: &["kbench"], read_only: false, destructive: false, params: &[("kernel", "string", "contract kernel name", true, true), ("cases", "integer", "L1 cases (default 4)", false, false), ("iters", "integer", "timed iterations (default 20)", false, false), ("run", "string", "native binary", false, false)] },
    Tool { name: "tfa_native_graph_check", sub: &["native", "graph-check"], read_only: false, destructive: false, params: &[("run", "string", "native binary", false, false), ("steps", "integer", "graph replays watched (default 20)", false, false)] },
    Tool { name: "tfa_native_mem_audit", sub: &["native", "mem-audit"], read_only: false, destructive: false, params: &[("envs", "integer", "target env count (default: the contract's env dim)", false, false), ("env_dim", "string", "env dim name (default n_env)", false, false), ("device_mb", "number", "device memory in MB (default: nvidia-smi)", false, false), ("trace", "string", "fta-prof Chrome trace of the end measurement", false, false)] },
    Tool { name: "tfa_bisect", sub: &["bisect"], read_only: false, destructive: false, params: &[("run", "string", "native binary (default native/run)", false, false), ("flags", "string", "all or comma list of flags", false, false), ("modules", "string", "all or comma list of modules (oracle mixing)", false, false), ("class", "string", "perf,numerics,algorithm", false, false)] },
    Tool { name: "tfa_train_eq", sub: &["train-eq"], read_only: false, destructive: false, params: &[("native_cmd", "string", "", false, false), ("reference_cmd", "string", "", false, false), ("reference_logs", "string", "", false, false), ("seeds", "integer", "default 3", false, false), ("metric", "string", "default episodic_return", false, false), ("samples", "integer", "", false, false), ("delta", "number", "default 0.05", false, false), ("background", "boolean", "detach", false, false)] },
    Tool { name: "tfa_judge", sub: &["judge"], read_only: false, destructive: false, params: &[("gap", "string", "gap analysis (default .tfa/gap.json)", false, false), ("dry_run", "boolean", "do not append .tfa/candidates.jsonl", false, false)] },
    Tool { name: "tfa_calib", sub: &["calib", "show"], read_only: true, destructive: false, params: &[("gpu", "string", "GPU name (default .tfa/sol.json device)", false, false)] },
    Tool { name: "tfa_spec_check", sub: &["spec", "check"], read_only: true, destructive: false, params: &[("only", "string", "run only steps whose path contains this", false, false)] },
    Tool { name: "tfa_contract_request", sub: &["contract", "request"], read_only: false, destructive: false, params: &[("what", "string", "the contract change needed", true, true), ("why", "string", "", false, false), ("module", "string", "", false, false), ("kernel", "string", "", false, false)] },
    Tool { name: "tfa_glossary_check", sub: &["glossary", "check"], read_only: true, destructive: false, params: &[("contract", "string", "contract path (default native/contract.yaml)", false, true)] },
    Tool { name: "tfa_native_resources", sub: &["native", "resources"], read_only: false, destructive: false, params: &[("log", "string", "saved nvcc -Xptxas -v output", false, false), ("sm", "integer", "compute capability, e.g. 89", false, false)] },
    Tool { name: "tfa_report", sub: &["report"], read_only: false, destructive: false, params: &[("out", "string", "default .tfa/REPORT.md", false, false)] },
];

pub const LONG: &[&str] = &["tfa_go", "tfa_baseline", "tfa_verify", "tfa_bisect", "tfa_train_eq"];

fn schema(t: &Tool) -> J {
    let mut props = serde_json::Map::new();
    let mut req = vec![];
    props.insert("path".into(), json!({"type": "string", "description": "project directory (default: server cwd)"}));
    props.insert("trigger".into(), json!({"type": "string", "description": "upstream verdict that led to this call, e.g. judge:diagnose or verify:fail"}));
    if LONG.contains(&t.name) {
        props.insert("background".into(), json!({"type": "boolean", "description": "run as a background job and return at once; poll with tfa_job_status {name}"}));
    }
    for (n, ty, d, r, _) in t.params {
        let mut s = json!({"type": ty, "description": d});
        if *ty == "array" {
            s["items"] = json!({"type": "string"});
        }
        props.insert(n.to_string(), s);
        if *r {
            req.push(n.to_string());
        }
    }
    json!({"type": "object", "properties": props, "required": req})
}

pub fn desc(name: &str) -> String {
    match crate::registry::get().get(name) {
        Some(e) => format!("{} {}", e.when_to_use, e.desc),
        None => String::new(),
    }
}

pub fn listed(role: &str) -> Vec<&'static Tool> {
    let core = crate::registry::get().core(role);
    TOOLS.iter().filter(|t| core.iter().any(|e| e.tool == t.name)).collect()
}

pub fn tools_list(role: &str) -> J {
    J::Array(
        listed(role)
            .into_iter()
            .map(|t| json!({"name": t.name, "description": desc(t.name), "inputSchema": schema(t),
                "annotations": {"readOnlyHint": t.read_only, "destructiveHint": t.destructive, "idempotentHint": t.read_only, "openWorldHint": false}}))
            .chain(std::iter::once(json!({"name": "tfa_result", "description": "Use when a result says delivery: page through a result larger than 32 KB (result_id, optional JSON pointer, byte offset/limit).",
                "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "result_id": {"type": "string"}, "pointer": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, "required": ["result_id"]},
                "annotations": {"readOnlyHint": true, "destructiveHint": false}})))
            .collect(),
    )
}

pub fn argv(t: &Tool, args: &J) -> Res<Vec<String>> {
    let mut v: Vec<String> = vec!["--json".into()];
    if let Some(p) = args["path"].as_str() {
        v.push("--project".into());
        v.push(p.into());
    }
    v.extend(t.sub.iter().map(|s| s.to_string()));
    let mut tail: Vec<String> = vec![];
    for (n, ty, _, req, pos) in t.params {
        let val = &args[*n];
        if val.is_null() {
            if *req {
                return err(format!("missing required argument `{n}`"));
            }
            continue;
        }
        let flag = format!("--{}", n.replace('_', "-"));
        let as_s = |x: &J| x.as_str().map(String::from).unwrap_or_else(|| x.to_string());
        if *pos {
            v.push(as_s(val));
        } else if (*n == "command" || *n == "args") && *ty == "array" {
            tail = val.as_array().ok_or(format!("`{n}` must be an array"))?.iter().map(as_s).collect();
        } else if *ty == "boolean" {
            if val.as_bool() == Some(true) {
                v.push(flag);
            }
        } else if *ty == "array" {
            for x in val.as_array().ok_or(format!("`{n}` must be an array"))? {
                v.push(flag.clone());
                v.push(as_s(x));
            }
        } else {
            v.push(flag);
            v.push(as_s(val));
        }
    }
    if !tail.is_empty() {
        v.push("--".into());
        v.extend(tail);
    }
    Ok(v)
}

fn results_dir(project: &Path) -> std::path::PathBuf {
    tfa_dir(project).join("results")
}

pub fn deliver(project: &Path, value: J) -> J {
    let s = value.to_string();
    if s.len() <= BUDGET {
        return value;
    }
    let id = format!("r{}-{}", now(), &sha256(s.as_bytes())[..8]);
    let _ = write_json(&results_dir(project).join(format!("{id}.json")), &value);
    let mut summary = serde_json::Map::new();
    if let Some(o) = value.as_object() {
        for (k, x) in o {
            let xs = x.to_string();
            summary.insert(k.clone(), if xs.len() <= 512 { x.clone() } else { json!(format!("<{} bytes, page with tfa_result pointer /{k}>", xs.len())) });
        }
    }
    summary.insert("delivery".into(), json!({"result_id": id, "bytes": s.len(), "budget": BUDGET, "how": "call tfa_result {result_id, pointer?, offset?, limit?}"}));
    J::Object(summary)
}

pub fn result_page(project: &Path, id: &str, pointer: Option<&str>, offset: usize, limit: usize) -> Res<J> {
    if !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
        return err("bad result_id");
    }
    let v = read_json(&results_dir(project).join(format!("{id}.json")))?;
    let sub = match pointer {
        Some(p) if !p.is_empty() => v.pointer(p).cloned().ok_or(format!("pointer {p} not found"))?,
        _ => v,
    };
    let s = serde_json::to_string_pretty(&sub).unwrap();
    let lim = limit.clamp(1, BUDGET);
    let mut a = offset.min(s.len());
    while !s.is_char_boundary(a) {
        a -= 1;
    }
    let mut b = (a + lim).min(s.len());
    while !s.is_char_boundary(b) {
        b -= 1;
    }
    Ok(json!({"result_id": id, "pointer": pointer, "offset": a, "next_offset": if b < s.len() { json!(b) } else { J::Null }, "total_bytes": s.len(), "chunk": &s[a..b]}))
}

fn call_tool(name: &str, args: &J, role: &str) -> J {
    let project = args["path"].as_str().map(std::path::PathBuf::from).unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
    let t0 = std::time::Instant::now();
    let r = call_inner(name, args, &project);
    let out_bytes = r["content"][0]["text"].as_str().map(str::len).unwrap_or(0);
    crate::registry::log_usage(&project, &crate::registry::Usage { role, tool: name, ms: t0.elapsed().as_millis(), out_bytes, trigger: args["trigger"].as_str(), cand_id: args["cand_id"].as_str().map(String::from) });
    r
}

fn call_inner(name: &str, args: &J, project: &Path) -> J {
    let project = project.to_path_buf();
    if name == "tfa_result" {
        return match result_page(&project, args["result_id"].as_str().unwrap_or(""), args["pointer"].as_str(), args["offset"].as_u64().unwrap_or(0) as usize, args["limit"].as_u64().unwrap_or(BUDGET as u64) as usize) {
            Ok(v) => json!({"content": [{"type": "text", "text": v["chunk"].as_str().unwrap_or("")}], "structuredContent": v}),
            Err(e) => json!({"isError": true, "content": [{"type": "text", "text": e}], "structuredContent": {"verdict": "fail", "error": e}}),
        };
    }
    let Some(t) = TOOLS.iter().find(|t| t.name == name) else {
        return json!({"isError": true, "content": [{"type": "text", "text": format!("unknown tool {name}")}], "structuredContent": {"verdict": "fail", "error": "unknown tool"}});
    };
    let av = match argv(t, args) {
        Ok(v) => v,
        Err(e) => return json!({"isError": true, "content": [{"type": "text", "text": e}], "structuredContent": {"verdict": "fail", "error": e, "fix": "pass the required arguments"}}),
    };
    if LONG.contains(&t.name) && args["background"].as_bool() == Some(true) {
        let job = format!("{}-{}", t.name.trim_start_matches("tfa_"), now());
        let skip = if av.get(1).map(|s| s.as_str()) == Some("--project") { 3 } else { 1 };
        return match crate::jobs::start_self(&project, &job, &av[skip..], None) {
            Ok(o) => json!({"content": [{"type": "text", "text": o.data.to_string()}], "structuredContent": o.data}),
            Err(e) => json!({"isError": true, "content": [{"type": "text", "text": e}], "structuredContent": {"verdict": "fail", "error": e}}),
        };
    }
    let exe = std::env::current_exe().unwrap_or_default();
    let out = std::process::Command::new(exe).args(&av).current_dir(&project).env("TFA_USAGE_LOGGED", "1").stdin(std::process::Stdio::null()).output();
    let (code, stdout, stderr) = match out {
        Ok(o) => (o.status.code().unwrap_or(1), String::from_utf8_lossy(&o.stdout).to_string(), String::from_utf8_lossy(&o.stderr).to_string()),
        Err(e) => (1, String::new(), e.to_string()),
    };
    let mut v: J = serde_json::from_str(stdout.trim()).unwrap_or_else(|_| json!({"output": stdout.trim(), "stderr": clip(&stderr, 4000)}));
    if !v.is_object() {
        v = json!({"output": v});
    }
    let failed = code != 0 || v["verdict"] == "fail";
    if v.get("verdict").is_none() {
        v["verdict"] = json!(if failed { "fail" } else { "info" });
    }
    if failed && v.get("error").is_none() && !stderr.trim().is_empty() {
        v["error"] = json!(clip(stderr.trim(), 4000));
    }
    let v = deliver(&project, v);
    let text = v.to_string();
    let mut r = json!({"content": [{"type": "text", "text": text}], "structuredContent": v});
    if failed {
        r["isError"] = json!(true);
    }
    r
}

pub const SKILL: &str = include_str!("../../skills/training-fast-anything/SKILL.md");
pub const RESOURCES: &[(&str, &str)] = &[
    ("SKILL.md", SKILL),
    ("numerics.md", include_str!("../../skills/training-fast-anything/numerics.md")),
    ("workflow.md", include_str!("../../skills/training-fast-anything/workflow.md")),
    ("domains/rl-env.md", include_str!("../../skills/training-fast-anything/domains/rl-env.md")),
    ("domains/llm.md", include_str!("../../skills/training-fast-anything/domains/llm.md")),
    ("domains/sim.md", include_str!("../../skills/training-fast-anything/domains/sim.md")),
    ("domains/kernels.md", include_str!("../../skills/training-fast-anything/domains/kernels.md")),
];

fn prompt(name: &str, args: &J) -> Option<J> {
    let body = match name {
        "speed_up_training" => format!("{SKILL}\n\n---\nSpeed up this training run: {}", args["command"].as_str().unwrap_or("(find out how training is started)")),
        _ => return None,
    };
    Some(json!({"description": name, "messages": [{"role": "user", "content": {"type": "text", "text": body}}]}))
}

pub fn handle(req: &J, role: &str) -> Option<J> {
    let id = req.get("id").cloned();
    let method = req["method"].as_str().unwrap_or("");
    let params = &req["params"];
    let result: Result<J, (i64, String)> = match method {
        "initialize" => Ok(json!({
            "protocolVersion": params["protocolVersion"].as_str().unwrap_or(PROTOCOL),
            "capabilities": {"tools": {"listChanged": false}, "prompts": {"listChanged": false}, "resources": {"listChanged": false}},
            "serverInfo": {"name": "tfa", "version": env!("CARGO_PKG_VERSION")},
            "instructions": "fast-train-anything: rebuild a training program natively (Rust host + CUDA kernels) and prove it is still correct. tfa_go runs the whole rebuild; tool verdicts carry next pointers to on-demand tools (tfa bisect, fta-prof run --mode deep, fta-prof check) that run from the shell. Look techniques up with tfa_onto_search, then tfa_explain one id. Never edit recordings or loosen tolerance yourself. Long tools take background=true; poll tfa_job_status and keep working meanwhile. Pass trigger (the upstream verdict) when a tool call follows one.",
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({"tools": tools_list(role)})),
        "tools/call" => Ok(call_tool(params["name"].as_str().unwrap_or(""), &params.get("arguments").cloned().unwrap_or(json!({})), role)),
        "prompts/list" => Ok(json!({"prompts": [
            {"name": "speed_up_training", "description": "Full native rebuild of a training command", "arguments": [{"name": "command", "required": false}]}]})),
        "prompts/get" => prompt(params["name"].as_str().unwrap_or(""), &params["arguments"]).ok_or((-32602, "unknown prompt".into())),
        "resources/list" => Ok(json!({"resources": RESOURCES.iter().map(|(n, _)| json!({"uri": format!("tfa://skills/training-fast-anything/{n}"), "name": n, "mimeType": "text/markdown"})).collect::<Vec<_>>()})),
        "resources/read" => {
            let uri = params["uri"].as_str().unwrap_or("");
            RESOURCES.iter().find(|(n, _)| uri.ends_with(&format!("/{n}"))).map(|(_, t)| json!({"contents": [{"uri": uri, "mimeType": "text/markdown", "text": t}]})).ok_or((-32602, format!("unknown resource {uri}")))
        }
        m if m.starts_with("notifications/") => return None,
        _ => Err((-32601, format!("method not found: {method}"))),
    };
    let id = id?;
    Some(match result {
        Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
        Err((c, m)) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": c, "message": m}}),
    })
}

pub fn serve(role: &str) {
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<J>(&line) {
            Ok(req) => handle(&req, role),
            Err(e) => Some(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": e.to_string()}})),
        };
        if let Some(r) = resp {
            let _ = writeln!(out, "{r}");
            let _ = out.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn argv_mapping() {
        let js = TOOLS.iter().find(|t| t.name == "tfa_job_start").unwrap();
        assert_eq!(argv(js, &json!({"name": "l4", "command": ["python", "eq.py"], "timeout": 600})).unwrap(), vec!["--json", "job", "start", "l4", "--timeout", "600", "--", "python", "eq.py"]);
        let st = TOOLS.iter().find(|t| t.name == "tfa_job_status").unwrap();
        assert_eq!(argv(st, &json!({})).unwrap(), vec!["--json", "job", "status"]);
        let cr = TOOLS.iter().find(|t| t.name == "tfa_contract_request").unwrap();
        assert_eq!(argv(cr, &json!({"what": "split obs", "module": "obs"})).unwrap(), vec!["--json", "contract", "request", "split obs", "--module", "obs"]);
        assert!(argv(cr, &json!({})).is_err());
        let v = TOOLS.iter().find(|t| t.name == "tfa_verify").unwrap();
        assert_eq!(argv(v, &json!({"module": "sim", "fast": true, "trigger": "judge:repair", "background": true})).unwrap(), vec!["--json", "verify", "--module", "sim", "--fast"]);
        assert!(schema(v)["properties"]["background"].is_object());
        assert!(schema(v)["properties"]["trigger"].is_object());
    }
    #[test]
    fn registry_is_the_source() {
        let names: Vec<&str> = TOOLS.iter().map(|t| t.name).collect();
        let mut names = names;
        names.push("tfa_result");
        let p = crate::registry::get().problems(&names);
        assert!(p.is_empty(), "{p:#?}");
        for t in TOOLS {
            assert!(desc(t.name).starts_with("Use when"), "{}", t.name);
        }
        for role in ["planner", "spec"] {
            let l = listed(role);
            assert!(!l.is_empty() && l.len() <= 10, "{role}: {}", l.len());
        }
    }
    #[test]
    fn paging() {
        let dir = std::env::temp_dir().join(format!("tfa-mcp-page-{}", std::process::id()));
        let big = json!({"verdict": "info", "rows": (0..5000).map(|i| format!("row {i}")).collect::<Vec<_>>()});
        let d = deliver(&dir, big);
        let id = d["delivery"]["result_id"].as_str().unwrap().to_string();
        let p = result_page(&dir, &id, Some("/rows"), 0, 1000).unwrap();
        assert!(p["chunk"].as_str().unwrap().contains("row 0"));
        assert!(p["next_offset"].is_number());
        let _ = std::fs::remove_dir_all(dir);
    }
    #[test]
    fn protocol_basics() {
        let r = handle(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}), "planner").unwrap();
        assert_eq!(r["result"]["serverInfo"]["name"], "tfa");
        let names = |role: &str| -> Vec<String> {
            let l = handle(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}), role).unwrap();
            l["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap().to_string()).collect()
        };
        let planner = names("planner");
        for n in ["tfa_go", "tfa_judge", "tfa_calib", "tfa_verify", "tfa_onto_search", "tfa_result"] {
            assert!(planner.iter().any(|x| x == n), "{n}");
        }
        assert!(!planner.iter().any(|x| x == "tfa_bisect"), "on-demand tools are reached through next pointers");
        let spec = names("spec");
        for n in ["tfa_spec_check", "tfa_spec_ask", "tfa_contract_request", "tfa_glossary_check"] {
            assert!(spec.iter().any(|x| x == n), "{n}");
        }
        assert!(handle(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}), "planner").is_none());
        let res = handle(&json!({"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": "tfa://skills/training-fast-anything/numerics.md"}}), "planner").unwrap();
        assert!(res["result"]["contents"][0]["text"].as_str().unwrap().len() > 100);
    }
}
