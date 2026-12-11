//! Background jobs: long checks (L4 training-outcome runs, long benches, fuzz, check, go) run detached so no
//! agent blocks on them. `tfa job start <name> -- <cmd>` returns at once; a detached runner
//! (`tfa __job-run`) executes the command, streams its output to `.tfa/jobs/<name>/output.log` and keeps
//! `.tfa/jobs/<name>/status.json` current (atomic rename). Poll with `tfa job status <name>` (MCP
//! `tfa_job_status`), stop with `tfa job stop <name>`.
use crate::unit::Outcome;
use crate::util::*;
use serde_json::{json, Value as J};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub fn jobs_dir(project: &Path) -> PathBuf {
    tfa_dir(project).join("jobs")
}

fn job_dir(project: &Path, name: &str) -> Res<PathBuf> {
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')) || name.starts_with('.') {
        return err(format!("bad job name `{name}` (letters, digits, - _ .)"));
    }
    Ok(jobs_dir(project).join(name))
}

/// Write via a temp file + rename so a poller never reads a half-written status.
fn write_atomic(p: &Path, v: &J) -> Res {
    let tmp = p.with_extension("json.tmp");
    write_json(&tmp, v)?;
    std::fs::rename(&tmp, p).map_err(|e| format!("{}: {e}", p.display()))
}

fn now_f() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

#[cfg(windows)]
pub fn pid_alive(pid: u32) -> bool {
    use std::ffi::c_void;
    extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn GetExitCodeProcess(h: *mut c_void, code: *mut u32) -> i32;
        fn CloseHandle(h: *mut c_void) -> i32;
    }
    // SAFETY: plain Win32 calls with valid out-params; the handle is closed before returning.
    unsafe {
        let h = OpenProcess(0x1000, 0, pid); // PROCESS_QUERY_LIMITED_INFORMATION
        if h.is_null() {
            return false;
        }
        let mut code = 0u32;
        let ok = GetExitCodeProcess(h, &mut code);
        CloseHandle(h);
        ok != 0 && code == 259 // STILL_ACTIVE
    }
}

#[cfg(not(windows))]
pub fn pid_alive(pid: u32) -> bool {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    // SAFETY: signal 0 only checks existence/permission.
    unsafe { kill(pid as i32, 0) == 0 }
}

/// Spawn detached from the caller (own process group, no console window; on Windows also out of the caller's job object when allowed).
fn spawn_detached(cmd: &mut Command) -> std::io::Result<std::process::Child> {
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const NO_WINDOW: u32 = 0x0800_0000;
        const NEW_GROUP: u32 = 0x0000_0200;
        const BREAKAWAY: u32 = 0x0100_0000;
        cmd.creation_flags(NO_WINDOW | NEW_GROUP | BREAKAWAY);
        match cmd.spawn() {
            Ok(c) => Ok(c),
            Err(_) => {
                cmd.creation_flags(NO_WINDOW | NEW_GROUP);
                cmd.spawn()
            }
        }
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
        cmd.spawn()
    }
}

/// Start `cmd` as background job `name` in `project`.
pub fn start(project: &Path, name: &str, cmd: &[String], timeout_s: Option<f64>) -> Res<Outcome> {
    if cmd.is_empty() {
        return err("give the command after --");
    }
    let project = &std::path::absolute(project).map_err(|e| e.to_string())?;
    let d = job_dir(project, name)?;
    if let Ok(s) = read_json(&d.join("status.json")) {
        if s["state"] == "running" && s["runner_pid"].as_u64().is_some_and(|p| pid_alive(p as u32)) {
            return Ok(Outcome::fail(&format!("job `{name}` is already running"), &format!("tfa job status {name} / tfa job stop {name}, or use another name")));
        }
    }
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
    let spec = json!({"name": name, "cmd": cmd, "timeout_s": timeout_s, "project": project, "created": now_f()});
    write_json(&d.join("job.json"), &spec)?;
    write_atomic(&d.join("status.json"), &json!({"name": name, "state": "starting", "cmd": cmd, "created": now_f()}))?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut c = Command::new(exe);
    c.arg("--project").arg(project).arg("__job-run").arg(name).current_dir(project);
    let child = spawn_detached(&mut c).map_err(|e| format!("cannot start the job runner: {e}"))?;
    let data = json!({"job": name, "state": "running", "runner_pid": child.id(), "status_file": d.join("status.json"), "log": d.join("output.log"),
        "poll": format!("tfa job status {name}  (MCP tfa_job_status {{\"name\": \"{name}\"}})"), "stop": format!("tfa job stop {name}")});
    let text = format!("started job `{name}` (runner pid {}) — poll: tfa job status {name}; stop: tfa job stop {name}\n  log: {}", child.id(), d.join("output.log").display());
    Ok(Outcome::new("info", data, text))
}

/// Background job running this same binary with `args` (plus `--json` so the final line is the result).
pub fn start_self(project: &Path, name: &str, args: &[String], timeout_s: Option<f64>) -> Res<Outcome> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?.display().to_string();
    let mut cmd = vec![exe];
    if !args.iter().any(|a| a == "--json") {
        cmd.push("--json".into());
    }
    cmd.extend(args.iter().cloned());
    start(project, name, &cmd, timeout_s)
}

/// The detached runner (`tfa __job-run <name>`).
pub fn run(project: &Path, name: &str) -> Res<()> {
    let d = job_dir(project, name)?;
    let spec = read_json(&d.join("job.json"))?;
    let cmd: Vec<String> = spec["cmd"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
    let timeout = spec["timeout_s"].as_f64().map(Duration::from_secs_f64);
    let log = std::fs::File::create(d.join("output.log")).map_err(|e| e.to_string())?;
    let log2 = log.try_clone().map_err(|e| e.to_string())?;
    let started = now_f();
    let t0 = Instant::now();
    let mut base = json!({"name": name, "cmd": cmd, "runner_pid": std::process::id(), "started": started, "timeout_s": spec["timeout_s"]});
    let mut c = Command::new(resolve_prog(&cmd[0]));
    c.args(&cmd[1..]).current_dir(project).env("TFA_JOB", name).stdin(Stdio::null()).stdout(log).stderr(log2);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    let mut child = match c.spawn() {
        Ok(ch) => ch,
        Err(e) => {
            base["state"] = json!("fail");
            base["error"] = json!(format!("{}: {e}", cmd[0]));
            base["ended"] = json!(now_f());
            return write_atomic(&d.join("status.json"), &base);
        }
    };
    base["child_pid"] = json!(child.id());
    base["state"] = json!("running");
    write_atomic(&d.join("status.json"), &base)?;
    let stop_file = d.join("stop");
    let (state, code) = loop {
        if let Some(st) = child.try_wait().map_err(|e| e.to_string())? {
            break (if st.success() { "pass" } else { "fail" }, st.code());
        }
        if stop_file.exists() {
            crate::benchx::kill_tree(child.id());
            let _ = child.wait();
            break ("stopped", None);
        }
        if timeout.is_some_and(|t| t0.elapsed() >= t) {
            crate::benchx::kill_tree(child.id());
            let _ = child.wait();
            break ("timeout", None);
        }
        std::thread::sleep(Duration::from_millis(200));
    };
    base["state"] = json!(state);
    base["exit_code"] = json!(code);
    base["ended"] = json!(now_f());
    base["elapsed_s"] = json!(t0.elapsed().as_secs_f64());
    // a `tfa --json` job ends with its JSON result on the last line
    let out = std::fs::read_to_string(d.join("output.log")).unwrap_or_default();
    if let Some(r) = out.lines().rev().find(|l| !l.trim().is_empty()).and_then(|l| serde_json::from_str::<J>(l.trim()).ok()).filter(|v| v.is_object()) {
        if state == "pass" && r["verdict"] == "fail" {
            base["state"] = json!("fail");
        }
        base["result"] = r;
    }
    write_atomic(&d.join("status.json"), &base)
}

fn tail(p: &Path, lines: usize, bytes: usize) -> String {
    let s = std::fs::read_to_string(p).unwrap_or_default();
    let v: Vec<&str> = s.lines().collect();
    let t = v[v.len().saturating_sub(lines)..].join("\n");
    if t.len() > bytes {
        let mut a = t.len() - bytes;
        while !t.is_char_boundary(a) {
            a += 1;
        }
        t[a..].to_string()
    } else {
        t
    }
}

/// Status of one job, with liveness check and log tail.
fn one(project: &Path, name: &str) -> Res<J> {
    let d = job_dir(project, name)?;
    let mut s = read_json(&d.join("status.json")).map_err(|_| format!("no job `{name}` (see tfa job status)"))?;
    let alive = s["runner_pid"].as_u64().is_some_and(|p| pid_alive(p as u32));
    if s["state"] == "running" && !alive {
        s["state"] = json!("lost");
        s["note"] = json!("runner is gone without a final status (machine restart or killed)");
    }
    if s["state"] == "starting" && s["created"].as_f64().is_some_and(|c| now_f() - c > 30.0) {
        s["state"] = json!("lost");
        s["note"] = json!("runner never started");
    }
    if s["state"] == "running" {
        s["elapsed_s"] = json!(now_f() - s["started"].as_f64().unwrap_or(now_f()));
    }
    let big = s["result"].to_string().len() > 8192;
    if big {
        s["result"] = json!(format!("<{} bytes: see status_file>", s["result"].to_string().len()));
    }
    s["log_tail"] = json!(tail(&d.join("output.log"), 15, 3000));
    s["status_file"] = json!(d.join("status.json"));
    s["log"] = json!(d.join("output.log"));
    Ok(s)
}

fn verdict_of(state: &str) -> &'static str {
    match state {
        "pass" => "pass",
        "fail" | "timeout" | "lost" => "fail",
        _ => "info",
    }
}

pub fn status(project: &Path, name: Option<&str>) -> Res<Outcome> {
    if let Some(n) = name {
        let s = one(project, n)?;
        let st = s["state"].as_str().unwrap_or("?").to_string();
        let mut text = format!("job `{n}`: {st}");
        if let Some(e) = s["elapsed_s"].as_f64() {
            text += &format!(" ({e:.0}s)");
        }
        if let Some(c) = s["exit_code"].as_i64() {
            text += &format!(" exit {c}");
        }
        if let Some(v) = s["result"]["verdict"].as_str() {
            text += &format!(", result verdict {v}");
        }
        text += &format!("\n--- log tail ---\n{}", s["log_tail"].as_str().unwrap_or(""));
        let mut data = s;
        data["verdict"] = json!(verdict_of(&st));
        return Ok(Outcome::new(verdict_of(&st), data, text));
    }
    let mut rows = vec![];
    let mut names: Vec<String> = std::fs::read_dir(jobs_dir(project)).map(|r| r.filter_map(|e| e.ok()).filter(|e| e.path().is_dir()).map(|e| e.file_name().to_string_lossy().to_string()).collect()).unwrap_or_default();
    names.sort();
    let mut text = String::new();
    for n in names {
        if let Ok(s) = one(project, &n) {
            text += &format!("{n:<24} {:<9} {}\n", s["state"].as_str().unwrap_or("?"), s["cmd"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(" ")).unwrap_or_default());
            rows.push(json!({"name": n, "state": s["state"], "elapsed_s": s["elapsed_s"], "exit_code": s["exit_code"]}));
        }
    }
    if rows.is_empty() {
        text = "no jobs".into();
    }
    Ok(Outcome::info(json!({"jobs": rows}), text))
}

pub fn stop(project: &Path, name: &str) -> Res<Outcome> {
    let d = job_dir(project, name)?;
    let mut s = read_json(&d.join("status.json")).map_err(|_| format!("no job `{name}`"))?;
    if !matches!(s["state"].as_str(), Some("running") | Some("starting")) {
        return Ok(Outcome::info(json!({"job": name, "state": s["state"]}), format!("job `{name}` is not running ({})", s["state"])));
    }
    std::fs::write(d.join("stop"), "").map_err(|e| e.to_string())?;
    let runner_alive = s["runner_pid"].as_u64().is_some_and(|p| pid_alive(p as u32));
    if runner_alive {
        // the runner kills the command tree and writes the final status
        let t = Instant::now();
        while t.elapsed() < Duration::from_secs(10) {
            if let Ok(x) = read_json(&d.join("status.json")) {
                if x["state"] != "running" {
                    return Ok(Outcome::info(json!({"job": name, "state": x["state"]}), format!("job `{name}`: {}", x["state"].as_str().unwrap_or("?"))));
                }
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    if let Some(p) = s["child_pid"].as_u64() {
        crate::benchx::kill_tree(p as u32);
    }
    s["state"] = json!("stopped");
    s["ended"] = json!(now_f());
    write_atomic(&d.join("status.json"), &s)?;
    Ok(Outcome::info(json!({"job": name, "state": "stopped"}), format!("job `{name}`: stopped")))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn names_are_checked() {
        let p = Path::new(".");
        assert!(job_dir(p, "l4-seed_1.a").is_ok());
        for bad in ["", "../x", "a/b", ".hidden", "a b"] {
            assert!(job_dir(p, bad).is_err(), "{bad}");
        }
        assert!(pid_alive(std::process::id()));
    }
}
