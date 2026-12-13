use crate::native_cli::{not_built, EvalArgs, Env};
use crate::registry::{rollup, USAGE};
use crate::util::*;
use serde_json::Value as J;
use std::path::{Path, PathBuf};

fn usage_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            usage_files(&p, out);
        } else if p.file_name().is_some_and(|n| n == "tool_usage.jsonl") {
            out.push(p);
        }
    }
}

pub fn report(env: &Env, a: &EvalArgs) -> Res<Outcome> {
    let results = env.path(&a.results);
    let mut files = vec![env.project.join(USAGE)];
    usage_files(&results, &mut files);
    files.retain(|f| f.exists());
    files.dedup();
    let rows: Vec<J> = files.iter().filter_map(|f| read_jsonl(f).ok()).flatten().collect();
    let mut ledger = rollup(&rows);
    ledger["sources"] = serde_json::json!(files);
    let out = if results.is_dir() { results.join("tool_ledger.json") } else { env.project.join(".tfa/tool_ledger.json") };
    if env.project.join(".tfa").is_dir() || results.is_dir() {
        write_json(&out, &ledger)?;
    }
    let mut text = format!("tool usage: {} calls from {} file(s)\n", rows.len(), files.len());
    text.push_str(&format!("  {:<24} {:>6} {:>10} {:>10} {:>9}\n", "tool", "calls", "ms", "out_bytes", "decision"));
    for t in ledger["tools"].as_array().into_iter().flatten() {
        text.push_str(&format!("  {:<24} {:>6} {:>10} {:>10} {:>9}\n", t["tool"].as_str().unwrap_or(""), t["calls"], t["ms"], t["out_bytes"], t["decision_changed"]));
    }
    let unused: Vec<&str> = ledger["unused"].as_array().into_iter().flatten().filter_map(|x| x.as_str()).collect();
    if !unused.is_empty() {
        text.push_str(&format!("  never called: {}\n", unused.join(", ")));
    }
    text.push_str(&format!("ledger: {}", out.display()));
    Ok(Outcome::info(ledger, text))
}

pub fn run(env: &Env, a: &EvalArgs) -> Res<Outcome> {
    match a.action.as_str() {
        "report" => report(env, a),
        _ => not_built("eval run"),
    }
}
