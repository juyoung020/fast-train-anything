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
    std::fs::create_dir_all(&dir).unwrap();
    let mut c = Command::new(EXE).arg("mcp").current_dir(&dir).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut i = c.stdin.take().unwrap();
    let path = dir.display().to_string().replace('\\', "/");
    writeln!(i, r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{}}}}"#).unwrap();
    writeln!(i, r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#).unwrap();
    writeln!(i, r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"tfa_rules","arguments":{{"path":"{path}","add":"never use the GPU in tests"}}}}}}"#).unwrap();
    writeln!(i, r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"tfa_gate","arguments":{{"path":"{path}","unit":"nope"}}}}}}"#).unwrap();
    drop(i);
    let lines: Vec<serde_json::Value> = BufReader::new(c.stdout.take().unwrap()).lines().map(|l| serde_json::from_str(&l.unwrap()).unwrap()).collect();
    c.wait().unwrap();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[1]["result"]["structuredContent"]["rules"][0].as_str().unwrap().split(" (added").next().unwrap(), "never use the GPU in tests");
    assert_eq!(lines[2]["result"]["isError"], true);
    assert_eq!(lines[2]["result"]["structuredContent"]["verdict"], "fail");
    let _ = std::fs::remove_dir_all(dir);
}
