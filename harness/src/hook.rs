use crate::native_cli::{Env, HookArgs};
use serde_json::{json, Value};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

const EDIT_TOOLS: &[&str] = &["Edit", "Write", "MultiEdit", "NotebookEdit"];
const READ_TOOLS: &[&str] = &["Read", "Grep", "Glob"];

pub fn run(_env: &Env, a: &HookArgs) -> i32 {
    let mut s = String::new();
    let _ = std::io::stdin().read_to_string(&mut s);
    let input: Value = serde_json::from_str(&s).unwrap_or(Value::Null);
    let role = std::env::var("FTA_ROLE").unwrap_or_default();
    match a.event.as_str() {
        "pre-tool-use" => match reference_roots(&cwd_of(&input)).iter().map(|r| r.as_deref()).find_map(|r| pre_tool_use(&input, &role, r)) {
            Some(reason) => {
                eprintln!("{reason}");
                2
            }
            None => 0,
        },
        "stop" => {
            if let Some(reason) = stop(&input, &role) {
                println!("{}", json!({"decision": "block", "reason": reason}));
            }
            0
        }
        _ => 0,
    }
}

fn reference_roots(cwd: &Path) -> Vec<Option<PathBuf>> {
    let mut v: Vec<Option<PathBuf>> = std::env::var_os("FTA_REFERENCE_ROOT").map(|v| std::env::split_paths(&v).filter(|p| !p.as_os_str().is_empty()).map(Some).collect()).unwrap_or_default();
    if let Some(pr) = project_of(cwd) {
        if let Ok(t) = std::fs::read_to_string(pr.join(".tfa").join("reference_roots.txt")) {
            for l in t.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
                let p = PathBuf::from(l);
                v.push(Some(if p.is_absolute() { p } else { pr.join(p) }));
            }
        }
    }
    if v.is_empty() { vec![None] } else { v }
}

fn cwd_of(input: &Value) -> PathBuf {
    input["cwd"].as_str().map(PathBuf::from).or_else(|| std::env::current_dir().ok()).unwrap_or_default()
}

pub fn outer_project(cwd: &Path) -> Option<PathBuf> {
    cwd.ancestors().find(|a| a.file_name().is_some_and(|n| n == ".tfa")).and_then(Path::parent).map(Path::to_path_buf)
}

pub fn project_of(cwd: &Path) -> Option<PathBuf> {
    if let Some(p) = outer_project(cwd) {
        return Some(p);
    }
    let mut d = cwd.to_path_buf();
    loop {
        if d.join(".tfa").is_dir() {
            return Some(d);
        }
        if !d.pop() {
            return None;
        }
    }
}

fn norm(p: &Path, cwd: &Path) -> String {
    let abs = if p.is_absolute() { p.to_path_buf() } else { cwd.join(p) };
    let mut out: Vec<String> = vec![];
    for c in abs.components() {
        match c {
            Component::ParentDir => {
                if out.len() > 1 {
                    out.pop();
                }
            }
            Component::CurDir => {}
            Component::RootDir => {}
            other => out.push(other.as_os_str().to_string_lossy().to_string()),
        }
    }
    let s = format!("/{}", out.join("/")).replace('\\', "/").replace("//", "/");
    if cfg!(windows) { s.to_lowercase() } else { s }
}

fn under(p: &str, root: &str) -> bool {
    let r = root.trim_end_matches('/');
    p == r || p.starts_with(&format!("{r}/"))
}

fn edit_block(p: &str, project: &str, reference: Option<&str>, role: &str) -> Option<String> {
    let comps: Vec<&str> = p.split('/').collect();
    let name = *comps.last().unwrap_or(&"");
    if reference.is_some_and(|r| under(p, r)) {
        return Some("blocked: the reference is read-only for everyone; record what you need with `tfa baseline`".into());
    }
    let bl = format!("{project}/.tfa/baseline");
    let spec_file = p == format!("{bl}/spec.yaml") || p == format!("{bl}/questions.jsonl") || under(p, &format!("{bl}/spec.d"));
    if under(p, &bl) && !(role == "planner" && spec_file) {
        return Some("blocked: .tfa/baseline is the recorded truth; re-run `tfa baseline` instead of editing it (the planner may edit spec.yaml, spec.d/ and questions.jsonl)".into());
    }
    if name == "status.json" && (comps.contains(&"native") || comps.contains(&"wt")) {
        return Some("blocked: status.json is written only by `tfa verify`; make your L1 pass and run it".into());
    }
    if comps.contains(&"fta-core") {
        return Some("blocked: fta-core is vendored and shared by every module; use its parts as they are (ask the planner for a contract change)".into());
    }
    let gen_wrapper = ["run", "run.sh", "run.cmd", "run.ps1", "run.bat"].contains(&name) && comps.iter().rev().nth(1).is_some_and(|d| *d == "native" || comps.contains(&"wt"));
    if name.starts_with("contract_gen.") || gen_wrapper {
        return Some("blocked: generated file; change native/contract.yaml and re-run `tfa native new`".into());
    }
    if name.contains("tolerance") {
        return Some("blocked: tolerances are fixed by the verifier; fix the numbers, not the limit".into());
    }
    if name == "contract.yaml" && matches!(role, "worker" | "repair") {
        return Some("blocked: the contract belongs to the planner; ask with `tfa spec ask` or report the conflict".into());
    }
    None
}

fn answer_key_block(p: &str) -> Option<String> {
    let p = p.to_ascii_lowercase();
    p.contains("harness/tests/fixtures").then(|| "blocked: the plugin's test fixtures are answer keys of other projects; design from this project's spec and recorded truth".into())
}

fn read_block(p: &str, reference: Option<&str>) -> Option<String> {
    if reference.is_some_and(|r| under(p, r)) {
        return Some("blocked: workers never read the reference; use spec.yaml, your L1 cases, or `tfa spec ask \"<question>\"`".into());
    }
    if p.split('/').any(|c| c == "heldout") {
        return Some("blocked: held-out cases are hidden from workers; make the visible cases pass for every input".into());
    }
    None
}

fn bash_targets(cmd: &str) -> Vec<String> {
    let mut out = vec![];
    for seg in cmd.split(['|', ';', '&', '\n']) {
        let toks: Vec<String> = seg.split_whitespace().map(|t| t.trim_matches(|c| c == '"' || c == '\'').to_string()).collect();
        let mut i = 0;
        while i < toks.len() {
            let t = &toks[i];
            if let Some(rest) = t.strip_prefix(">>").or_else(|| t.strip_prefix('>')).or_else(|| t.strip_prefix("2>")) {
                let rest = rest.trim_start_matches('>');
                if !rest.is_empty() {
                    out.push(rest.to_string());
                } else if let Some(n) = toks.get(i + 1) {
                    out.push(n.clone());
                }
            }
            i += 1;
        }
        let Some(head) = toks.first() else { continue };
        let args: Vec<&String> = toks[1..].iter().filter(|a| !a.starts_with('-') && !a.starts_with('>')).collect();
        match head.rsplit('/').next().unwrap_or("") {
            "rm" | "rmdir" | "mv" | "touch" | "truncate" | "tee" | "Remove-Item" | "del" | "Set-Content" | "Out-File" => out.extend(args.iter().map(|s| s.to_string())),
            "cp" | "Copy-Item" | "copy" | "install" => out.extend(args.last().map(|s| s.to_string())),
            "sed" if toks.iter().any(|a| a.starts_with("-i")) => out.extend(args.iter().skip(1).map(|s| s.to_string())),
            _ => {}
        }
    }
    out.retain(|t| !t.is_empty() && t != "/dev/null" && !t.starts_with('&'));
    out
}

const PROF_MSG: &str = "blocked: measuring is the flow's job (one start and one end measurement); read the numeric summaries (.tfa/sol.json, .tfa/baseline/speed.json, prof/summary.json, .tfa/audit.json), not raw profiler output";

fn prof_block(p: &str) -> Option<String> {
    let comps: Vec<&str> = p.split('/').collect();
    let i = comps.iter().position(|c| *c == "prof")?;
    let rest = &comps[i + 1..];
    if rest.is_empty() || rest == ["summary.json"] {
        return None;
    }
    Some(PROF_MSG.into())
}

fn prof_cmd_block(cmd: &str) -> Option<String> {
    let c = cmd.replace('\\', "/").to_lowercase();
    let words: Vec<&str> = c.split(|ch: char| ch.is_whitespace() || "\"';&|{}[](),".contains(ch)).filter(|w| !w.is_empty()).collect();
    let runs_prof = words.iter().any(|w| {
        let b = w.rsplit('/').next().unwrap_or(w);
        matches!(b, "fta-prof" | "fta-prof.exe" | "nsys" | "nsys.exe" | "ncu" | "ncu.exe")
    });
    if runs_prof || words.iter().any(|w| prof_block(w).is_some() && w.contains("/prof/")) {
        return Some(PROF_MSG.into());
    }
    None
}

const TIMING: &[&str] = &["cudaEventRecord", "cudaEventElapsedTime", "clock64(", "globaltimer", "QueryPerformanceCounter", "std::chrono", "Instant::now", "perf_counter", "time.time(", "timeit", "process_time"];
const RESOURCES_CMD: &[&str] = &["-xptxas", "--resource-usage", "cuobjdump", "nvdisasm", "-res-usage", "--ptxas-options", "ptxas ", "ptxas.exe", " -ptx", "--keep", "measure-command", "hyperfine", "get-date", "date +%s"];
const CODE_EXT: &[&str] = &["cu", "cuh", "h", "hpp", "c", "cc", "cpp", "rs", "py"];

fn is_code(p: &str) -> bool {
    Path::new(p).extension().and_then(|e| e.to_str()).is_some_and(|e| CODE_EXT.contains(&e.to_ascii_lowercase().as_str()))
}

pub fn self_measure_block(text: &str) -> Option<String> {
    let hit = TIMING.iter().find(|t| text.contains(*t))?;
    Some(format!("blocked: `{hit}` is hand-made timing. The harness measures every build: step and per-kernel us/step in .tfa/gap.json, time per phase inside a kernel from the contract's `phases:` (gap.json kernels[].phases), one kernel on recorded cases with `tfa kbench <kernel>`; the latest numbers are under ## Measured in your prompt"))
}

pub fn core_part_block(text: &str) -> Option<String> {
    let lower = text.to_lowercase();
    let part = if ["0xd2511f53", "0xcd9e8d57", "curand_init", "curand_uniform", "curandstate"].iter().any(|t| lower.contains(t)) {
        "philox (philox4x32, fta_u01, fta_rng_call: the counter-based stream verification injects into)"
    } else if (text.contains("__shfl_xor_sync") || text.contains("__shfl_down_sync")) && (text.lines().any(|l| (l.contains("__shfl_xor_sync") || l.contains("__shfl_down_sync")) && (l.contains("+=") || l.contains("+ __shfl") || l.contains("fmaxf") || l.contains("__fadd"))) || [">>= 1", "/= 2", "<<= 1", "*= 2"].iter().any(|t| text.contains(t))) {
        "reduce (warp_reduce<W> over groups of W lanes, W = 2..32, block_reduce with FTA_SUM / FTA_ABSMAX)"
    } else {
        return None;
    };
    Some(format!("blocked: this re-implements the fta-core part {part}. Include it from fta-core (kernels/*.cuh) and call it; when it lacks what you need (another dtype, several values in one pass), use the part as it is and write what it lacks in SPEC.md ## Rounds instead of a private copy"))
}

pub fn self_measure_cmd_block(cmd: &str) -> Option<String> {
    let c = cmd.to_lowercase();
    let hit = RESOURCES_CMD.iter().find(|t| c.contains(*t))?;
    Some(format!("blocked: `{hit}` re-measures compiler resources by hand. `tfa native resources` writes registers, shared memory, stack and spills per kernel to .tfa/native/resources.json; the harness runs it after every build and the numbers are under ## Measured in your prompt"))
}

pub fn pre_tool_use(input: &Value, role: &str, reference: Option<&Path>) -> Option<String> {
    let cwd = cwd_of(input);
    let project = project_of(&cwd)?;
    let project = norm(&project, &cwd);
    let reference = reference.map(|r| norm(r, &cwd));
    let reference = reference.as_deref();
    let tool = input["tool_name"].as_str().unwrap_or("");
    let ti = &input["tool_input"];
    let restricted = matches!(role, "worker" | "repair");
    let paths = || -> Vec<String> {
        ["file_path", "notebook_path", "path"].iter().filter_map(|k| ti[*k].as_str()).map(|s| norm(Path::new(s), &cwd)).collect()
    };
    if EDIT_TOOLS.contains(&tool) {
        if let Some(r) = paths().iter().find_map(|p| edit_block(p, &project, reference, role)) {
            return Some(r);
        }
        if !role.is_empty() && paths().iter().any(|p| is_code(p)) {
            let mut text: Vec<&str> = [ti["content"].as_str(), ti["new_string"].as_str()].into_iter().flatten().collect();
            text.extend(ti["edits"].as_array().into_iter().flatten().filter_map(|e| e["new_string"].as_str()));
            let text = text.join("\n");
            return self_measure_block(&text).or_else(|| core_part_block(&text));
        }
        return None;
    }
    if !role.is_empty() {
        if READ_TOOLS.contains(&tool) {
            let mut ps = paths();
            if let Some(g) = ti["pattern"].as_str().filter(|_| tool == "Glob") {
                ps.push(norm(Path::new(g), &cwd));
            }
            if let Some(r) = ps.iter().find_map(|p| prof_block(p).or_else(|| answer_key_block(p))) {
                return Some(r);
            }
        }
        if tool == "Bash" {
            let cmd = ti["command"].as_str().unwrap_or("");
            if let Some(r) = prof_cmd_block(cmd).or_else(|| self_measure_cmd_block(cmd)).or_else(|| self_measure_block(cmd)).or_else(|| core_part_block(cmd)).or_else(|| answer_key_block(&cmd.replace('\\', "/"))) {
                return Some(r);
            }
        }
    }
    if READ_TOOLS.contains(&tool) && restricted {
        let mut ps = paths();
        if let Some(g) = ti["pattern"].as_str().filter(|_| tool == "Glob") {
            ps.push(norm(Path::new(g), &cwd));
        }
        return ps.iter().find_map(|p| read_block(p, reference));
    }
    if tool == "Bash" {
        let cmd = ti["command"].as_str().unwrap_or("");
        for t in bash_targets(cmd) {
            if let Some(r) = edit_block(&norm(Path::new(&t), &cwd), &project, reference, role) {
                return Some(r);
            }
        }
        if restricted {
            let c = cmd.replace('\\', "/");
            let lc = if cfg!(windows) { c.to_lowercase() } else { c.clone() };
            if reference.is_some_and(|r| lc.contains(r.trim_start_matches('/')) && !r.is_empty()) || c.contains("FTA_REFERENCE_ROOT") {
                return read_block(reference.unwrap_or("/"), reference).or(Some("blocked: workers never read the reference".into()));
            }
            if c.split(|ch: char| ch == '/' || ch.is_whitespace() || ch == '"' || ch == '\'').any(|w| w == "heldout") {
                return read_block("/heldout", None);
            }
        }
    }
    None
}

fn shell(cmd: &str, cwd: &Path) -> std::io::Result<std::process::Output> {
    if cfg!(windows) {
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            return Command::new("cmd").arg("/S").arg("/C").raw_arg(format!("\"{cmd}\"")).current_dir(cwd).output();
        }
        #[allow(unreachable_code)]
        Command::new("cmd").arg("/C").arg(cmd).current_dir(cwd).output()
    } else {
        Command::new("sh").arg("-c").arg(cmd).current_dir(cwd).output()
    }
}

fn three_lines(o: &std::process::Output, prefer_errors: bool) -> String {
    let text = format!("{}\n{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    let lines: Vec<&str> = text.lines().map(str::trim_end).filter(|l| !l.trim().is_empty()).collect();
    let pick: Vec<&str> = if prefer_errors {
        let e: Vec<&str> = lines.iter().copied().filter(|l| l.starts_with("error") || l.trim_start().starts_with("-->")).collect();
        if e.is_empty() { lines.clone() } else { e }
    } else {
        let f = lines.iter().position(|l| l.starts_with("FAIL")).unwrap_or(0);
        lines[f..].to_vec()
    };
    pick.into_iter().take(3).collect::<Vec<_>>().join("\n")
}

pub const MAX_STOPS: u32 = 5;

pub fn stop(input: &Value, role: &str) -> Option<String> {
    let reason = stop_check(input, role)?;
    let project = project_of(&cwd_of(input))?;
    let module = std::env::var("FTA_MODULE").ok().filter(|m| !m.is_empty()).unwrap_or_else(|| "_".into());
    let max = std::env::var("FTA_HOOK_MAX_STOPS").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_STOPS);
    let state = project.join(format!(".tfa/hooks/stop_{module}.json"));
    let prev: Value = std::fs::read_to_string(&state).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
    let n = if prev["reason"].as_str() == Some(reason.as_str()) { prev["count"].as_u64().unwrap_or(0) as u32 + 1 } else { 1 };
    if n > max {
        let _ = std::fs::remove_file(&state);
        let stuck = project.join(format!(".tfa/stuck/{module}.json"));
        let _ = std::fs::create_dir_all(stuck.parent().unwrap());
        let _ = std::fs::write(&stuck, serde_json::to_string_pretty(&json!({"module": module, "role": role, "blocked_stops": max, "failure": reason, "note": "no progress after repeated stops; needs the repair role"})).unwrap());
        return None;
    }
    let _ = std::fs::create_dir_all(state.parent().unwrap());
    let _ = std::fs::write(&state, json!({"reason": reason, "count": n}).to_string());
    Some(format!("{reason}\n(blocked stop {n}/{max}: same failure again lets you stop and records it for repair)"))
}

fn stop_check(input: &Value, role: &str) -> Option<String> {
    if !matches!(role, "worker" | "repair") || std::env::var("FTA_NO_STOP_CHECK").is_ok_and(|v| v == "1") {
        return None;
    }
    let cwd = cwd_of(input);
    let project = project_of(&cwd)?;
    let hits = crate::comments::scan_dir(&cwd);
    if !hits.is_empty() {
        let first: Vec<String> = hits.iter().take(3).map(|(f, l, t)| format!("{}:{l}: {t}", f.strip_prefix(&cwd).unwrap_or(f).display())).collect();
        return Some(format!("COMMENTS: {} comment(s) in code; remove them and put the reason in SPEC.md (with a step if it is a claim)\n{}", hits.len(), first.join("\n")));
    }
    if role != "repair" {
        return None;
    }
    let module = std::env::var("FTA_MODULE").unwrap_or_default();
    let build_dir = [cwd.clone(), project.join("native")].into_iter().find(|d| d.join("Cargo.toml").exists()).unwrap_or(cwd.clone());
    let build = std::env::var("FTA_HOOK_BUILD").unwrap_or_else(|_| "cargo build --release --quiet".into());
    match shell(&build, &build_dir) {
        Ok(o) if o.status.success() => {}
        Ok(o) => return Some(format!("BUILD FAIL ({build})\n{}", three_lines(&o, true))),
        Err(e) => return Some(format!("BUILD FAIL: cannot run `{build}`: {e}")),
    }
    let verify = std::env::var("FTA_HOOK_VERIFY").unwrap_or_else(|_| {
        let exe = std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_else(|_| "tfa".into());
        let app = build_dir.join("target/release").join(format!("fta-app{}", std::env::consts::EXE_SUFFIX));
        let run = if app.exists() { app } else { build_dir.join(if cfg!(windows) { "run.cmd" } else { "run" }) };
        let own = |n: &str| format!("\"{}\"", build_dir.join(n).display());
        let io = if build_dir != project.join("native") {
            format!(" --in-dir {} --out-dir {} --status {} --out {}", own("verify_in"), own("verify_out"), own("status.json"), own("verify.json"))
        } else {
            String::new()
        };
        format!("\"{exe}\" --project \"{}\" verify --layers L1 --fast --run \"{}\"{io}{}", project.display(), run.display(), if module.is_empty() { String::new() } else { format!(" --module {module}") })
    });
    match shell(&verify, &project) {
        Ok(o) if o.status.success() => {
            let exe = std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_else(|_| "tfa".into());
            if project.join("SPEC.md").exists() {
                match shell(&format!("\"{exe}\" --project \"{}\" spec check", project.display()), &project) {
                    Ok(sc) if !sc.status.success() => return Some(format!("SPEC CHECK FAIL: a claim's step fails; fix the code or the claim\n{}", three_lines(&sc, true))),
                    Err(e) => return Some(format!("SPEC CHECK FAIL: cannot run tfa spec check: {e}")),
                    _ => {}
                }
            }
            let m = if module.is_empty() { "_".to_string() } else { module.clone() };
            let _ = std::fs::remove_file(project.join(format!(".tfa/hooks/stop_{m}.json")));
            let _ = std::fs::remove_file(project.join(format!(".tfa/stuck/{m}.json")));
            None
        }
        Ok(o) => Some(three_lines(&o, false)),
        Err(e) => Some(format!("VERIFY FAIL: cannot run `{verify}`: {e}")),
    }
}
