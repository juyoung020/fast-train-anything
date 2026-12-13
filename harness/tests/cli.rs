use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

const EXE: &str = env!("CARGO_BIN_EXE_tfa");

#[test]
fn selftest_catches_every_plant() {
    let o = Command::new(EXE).args(["selftest"]).output().unwrap();
    let s = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success(), "{s}\n{}", String::from_utf8_lossy(&o.stderr));
    assert!(s.starts_with("PASS selftest"), "{s}");
}

#[test]
fn mcp_stdio_roundtrip() {
    let dir = std::env::temp_dir().join(format!("tfa-mcp-it-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join(".tfa")).unwrap();
    let mut c = Command::new(EXE).args(["mcp", "--role", "repair"]).current_dir(&dir).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut i = c.stdin.take().unwrap();
    let path = dir.display().to_string().replace('\\', "/");
    writeln!(i, r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{}}}}"#).unwrap();
    writeln!(i, r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#).unwrap();
    writeln!(i, r#"{{"jsonrpc":"2.0","id":2,"method":"tools/list"}}"#).unwrap();
    writeln!(i, r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"tfa_kbench","arguments":{{"path":"{path}","trigger":"judge:repair","kernel":"k"}}}}}}"#).unwrap();
    drop(i);
    let lines: Vec<serde_json::Value> = BufReader::new(c.stdout.take().unwrap()).lines().map(|l| serde_json::from_str(&l.unwrap()).unwrap()).collect();
    c.wait().unwrap();
    assert_eq!(lines.len(), 3);
    let tools: Vec<&str> = lines[1]["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert!(tools.contains(&"tfa_kbench") && !tools.contains(&"tfa_go"), "{tools:?}");
    assert!(lines[1]["result"]["tools"].as_array().unwrap().iter().all(|t| t["description"].as_str().unwrap().starts_with("Use when")));
    assert_eq!(lines[2]["result"]["isError"], true);
    assert_eq!(lines[2]["result"]["structuredContent"]["verdict"], "fail");
    let usage = std::fs::read_to_string(dir.join(".tfa/tool_usage.jsonl")).unwrap();
    let rows: Vec<serde_json::Value> = usage.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(rows.len(), 1, "{usage}");
    assert_eq!(rows[0]["tool"], "tfa_kbench");
    assert_eq!(rows[0]["role"], "repair");
    assert_eq!(rows[0]["tier"], "core");
    assert_eq!(rows[0]["trigger"], "judge:repair");
    assert!(rows[0]["decision_changed"].is_null() && rows[0]["unique_kill"].is_null());
    let o = Command::new(EXE).args(["--json", "job", "status"]).current_dir(&dir).output().unwrap();
    assert!(o.status.code().is_some());
    let o = Command::new(EXE).args(["--json", "eval", "report", "--results", "none"]).current_dir(&dir).output().unwrap();
    let r: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    let kb = r["tools"].as_array().unwrap().iter().find(|t| t["tool"] == "tfa_kbench").unwrap();
    assert_eq!(kb["calls"], 1);
    assert!(r["tools"].as_array().unwrap().iter().any(|t| t["tool"] == "tfa_job_status" && t["calls"] == 1));
    let _ = std::fs::remove_dir_all(dir);
}
