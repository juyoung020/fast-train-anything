use crate::native_cli::{paths, Env};
use crate::util::Outcome;
use crate::util::Res;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Claim {
    pub id: String,
    pub line: usize,
    pub text: String,
    pub steps: Vec<String>,
}

pub fn claims(md: &str) -> Vec<Claim> {
    let mut v = vec![];
    for (i, l) in md.lines().enumerate() {
        let t = l.trim_start().trim_start_matches(['-', '*']).trim_start();
        let Some(after) = t.strip_prefix("[claim") else { continue };
        let Some((id, rest)) = after.split_once(']') else { continue };
        let id = id.trim().to_string();
        let mut steps = vec![];
        let mut from = 0;
        while let Some(p) = rest[from..].find("spec/steps/") {
            let s = from + p;
            let e = rest[s..].find(|c: char| c.is_whitespace() || ")]`'\",".contains(c)).map(|x| s + x).unwrap_or(rest.len());
            steps.push(rest[s..e].trim_end_matches('/').to_string());
            from = e;
        }
        v.push(Claim { id, line: i + 1, text: rest.trim().to_string(), steps });
    }
    v
}

pub fn steps(project: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(project.join(paths::SPEC_STEPS)).map(|rd| rd.flatten().map(|e| e.path()).collect()).unwrap_or_default();
    v.retain(|p| p.file_name().is_some_and(|n| !n.to_string_lossy().starts_with('.') && n != "target"));
    v.sort();
    v
}

fn command(step: &Path) -> Option<Command> {
    let ext = step.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let py = crate::baseline::python(None);
    let mut c = if step.is_dir() {
        if step.join("Cargo.toml").exists() {
            let mut c = Command::new("cargo");
            c.args(["run", "--release", "-q", "--manifest-path"]).arg(step.join("Cargo.toml"));
            c
        } else if step.join("run.py").exists() {
            let mut c = Command::new(crate::util::resolve_prog(&py));
            c.arg(step.join("run.py"));
            c
        } else if step.join("run.sh").exists() {
            let mut c = Command::new("sh");
            c.arg(step.join("run.sh"));
            c
        } else {
            return None;
        }
    } else {
        match ext.as_str() {
            "py" => { let mut c = Command::new(crate::util::resolve_prog(&py)); c.arg(step); c }
            "sh" => { let mut c = Command::new("sh"); c.arg(step); c }
            "cmd" | "bat" => { let mut c = Command::new("cmd"); c.arg("/C").arg(step); c }
            "ps1" => { let mut c = Command::new("powershell"); c.args(["-NoProfile", "-File"]).arg(step); c }
            _ => return None,
        }
    };
    c.env("FTA_SPEC_STEP", step);
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        let path = std::env::var_os("PATH").unwrap_or_default();
        let joined = std::env::join_paths(std::iter::once(dir).chain(std::env::split_paths(&path))).unwrap_or(path);
        c.env("PATH", joined);
    }
    Some(c)
}

pub const STEP_TIMEOUT_S: f64 = 300.0;

pub const MEASURED_FILES: &str = ".tfa/native/resources.json (tfa native resources: registers, shared memory, stack, spills), .tfa/gap.json (end measurement: us per kernel and phase, occupancy, waves, local bytes, bank conflicts) or .tfa/sol.json (tfa sol: bounds and op latencies)";
const HW_WORDS: &[&str] = &["regs", "register", "registers", "spill", "spills", "smem", "shared memory", "sharedmem", "occupancy", "waves", "stack_bytes", "local memory", "bank conflict", "bank conflicts", "latency", "bandwidth", "us per", "step_us"];
const HW_NUMBERS: &[&str] = &["16384", "65536", "101376", "49152", "102400", "167936", "232448"];
const MEASURED_REFS: &[&str] = &["resources.json", "gap.json", "sol.json", "speed.json", "kbench", "tfa native resources", "tfa sol"];

fn files_under(p: &Path, out: &mut Vec<PathBuf>) {
    if p.is_dir() {
        for e in std::fs::read_dir(p).into_iter().flatten().flatten() {
            let q = e.path();
            if q.file_name().is_some_and(|n| n != "target" && n != "__pycache__") {
                files_under(&q, out);
            }
        }
    } else if p.is_file() {
        out.push(p.to_path_buf());
    }
}

fn is_word(text: &str, w: &str) -> bool {
    let b = text.as_bytes();
    text.match_indices(w).any(|(i, _)| {
        let ok = |c: Option<&u8>| c.is_none_or(|c| !(c.is_ascii_alphanumeric() || *c == b'_' || *c == b'.'));
        ok(i.checked_sub(1).and_then(|j| b.get(j))) && ok(b.get(i + w.len()))
    })
}

fn code_lines(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .filter(|l| !(l.starts_with('#') || l.starts_with("//") || l.contains("print(") || l.contains("println!") || l.contains("eprint")))
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn hand_measured(step: &Path) -> Option<String> {
    let mut files = vec![];
    files_under(step, &mut files);
    let text: String = files.iter().map(|f| std::fs::read_to_string(f).unwrap_or_default().to_lowercase()).collect::<Vec<_>>().join("\n");
    let code = code_lines(&text);
    if let Some(n) = HW_NUMBERS.iter().find(|n| is_word(&code, n)) {
        return Some(n.to_string());
    }
    let mut refs = code.clone();
    if let Some(lib) = step.parent().and_then(|d| d.parent()).map(|d| d.join("lib")) {
        let mut lf = vec![];
        files_under(&lib, &mut lf);
        refs += &lf.iter().map(|f| code_lines(&std::fs::read_to_string(f).unwrap_or_default().to_lowercase())).collect::<Vec<_>>().join("\n");
    }
    if MEASURED_REFS.iter().any(|r| refs.contains(r)) {
        return None;
    }
    HW_WORDS.iter().find(|w| is_word(&text, w)).map(|w| w.to_string())
}

fn run_step(c: &mut std::process::Command, project: &Path) -> Result<(bool, String), String> {
    let log = std::env::temp_dir().join(format!("tfa_spec_step_{}_{}.log", std::process::id(), crate::util::now()));
    let f = std::fs::File::create(&log).map_err(|e| e.to_string())?;
    let f2 = f.try_clone().map_err(|e| e.to_string())?;
    let mut ch = c.current_dir(project).stdout(f).stderr(f2).stdin(std::process::Stdio::null()).spawn().map_err(|e| e.to_string())?;
    let secs = std::env::var("FTA_SPEC_STEP_TIMEOUT").ok().and_then(|v| v.parse().ok()).unwrap_or(STEP_TIMEOUT_S);
    let st = crate::util::wait_timeout(&mut ch, secs);
    let text = std::fs::read(&log).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
    let _ = std::fs::remove_file(&log);
    match st {
        Some(s) => Ok((s.success(), text)),
        None => Ok((false, format!("{text}\ntimed out after {secs} s (FTA_SPEC_STEP_TIMEOUT)"))),
    }
}

pub fn run(env: &Env, only: Option<&str>) -> Res<Outcome> {
    let project = std::path::absolute(&env.project).map_err(|e| e.to_string())?;
    let spec = project.join(paths::SPEC_DOC);
    let md = std::fs::read_to_string(&spec).map_err(|_| format!("{} missing: tfa native new scaffolds it (the planner writes it)", spec.display()))?;
    let cl = claims(&md);
    let all = steps(&project);
    let rel = |p: &Path| p.strip_prefix(&project).unwrap_or(p).display().to_string().replace('\\', "/");
    let mut problems: Vec<String> = vec![];
    for c in &cl {
        if c.steps.is_empty() {
            problems.push(format!("SPEC.md:{} claim without a step: {}", c.line, crate::util::clip(&c.text, 70)));
        }
        for s in &c.steps {
            if !project.join(s).exists() {
                problems.push(format!("SPEC.md:{} names {s}, which does not exist", c.line));
            }
        }
    }
    let mut ids = std::collections::BTreeSet::new();
    for c in &cl {
        if c.id.is_empty() {
            problems.push(format!("SPEC.md:{} claim without id: write [claim S-<n>]", c.line));
        } else if !ids.insert(c.id.clone()) {
            problems.push(format!("SPEC.md:{} duplicate claim id {}", c.line, c.id));
        }
    }
    let root = env.plugin_root().ok();
    problems.extend(residue(&project, &md, root.as_deref()));
    for s in &all {
        if let Some(w) = hand_measured(s) {
            problems.push(format!("{}: works out `{w}` by hand; read it from {MEASURED_FILES}", rel(s)));
        }
    }
    let mut results = vec![];
    for s in all.iter().filter(|s| only.map_or(true, |o| rel(s).contains(o))) {
        let Some(mut c) = command(s) else {
            problems.push(format!("{}: no runner (use .py .sh .cmd .ps1, or a dir with Cargo.toml / run.py / run.sh)", rel(s)));
            continue;
        };
        let (ok, tail) = match run_step(&mut c, &project) {
            Ok((ok, t)) => (ok, t.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").to_string()),
            Err(e) => (false, e),
        };
        if !ok {
            problems.push(format!("{} fails: {}", rel(s), crate::util::clip(&tail, 90)));
        }
        results.push(json!({"step": rel(s), "pass": ok, "last_line": tail}));
    }
    let unclaimed: Vec<String> = all.iter().map(|s| rel(s)).filter(|s| !cl.iter().any(|c| c.steps.iter().any(|x| x == s))).collect();
    for u in &unclaimed {
        problems.push(format!("{u}: no claim names it (delete the step or add its claim)"));
    }
    let data = json!({"claims": cl, "steps": results, "unclaimed_steps": unclaimed, "problems": problems});
    if problems.is_empty() {
        let text = format!("PASS spec  {} claims, {} steps run", cl.len(), results.len());
        return Ok(Outcome::new("pass", data, text));
    }
    let mut lines = vec![format!("FAIL spec  {} problem(s)", problems.len())];
    lines.extend(problems.iter().take(8).map(|p| format!("  {p}")));
    if problems.len() > 8 {
        lines.push(format!("  ... {} more (--json)", problems.len() - 8));
    }
    lines.push("fix: update SPEC.md and its steps first, then regenerate the contract/code (planner)".into());
    Ok(Outcome::new("fail", data, lines.join("\n")))
}

pub const ROUNDS_HEADING: &str = "## Rounds";

const HISTORY_WORDS: &[&str] = &["previously", "old", "deprecated", "no longer", "formerly", "legacy", "obsolete", "todo", "used to", "superseded"];

pub fn residue(project: &Path, md: &str, root: Option<&Path>) -> Vec<String> {
    let mut v = vec![];
    let mut log = false;
    for (i, l) in md.lines().enumerate() {
        if l.starts_with("## ") {
            log = l.trim() == ROUNDS_HEADING;
        }
        if log {
            continue;
        }
        let low = l.to_lowercase();
        if l.contains("~~") {
            v.push(format!("SPEC.md:{} struck-through text: delete it (git keeps history)", i + 1));
        }
        for w in HISTORY_WORDS {
            let hit = low.match_indices(w).any(|(p, _)| {
                let word = |c: char| c.is_alphanumeric() || c == '_' || c == '`';
                let b = low[..p].chars().next_back().map_or(true, |c| !word(c));
                let a = low[p + w.len()..].chars().next().map_or(true, |c| !word(c));
                b && a
            });
            if hit {
                v.push(format!("SPEC.md:{} history word `{w}`: state only what is true now", i + 1));
                break;
            }
        }
    }
    for r in crate::glossary::change_requests(md) {
        if r.status != "open" {
            v.push(format!("SPEC.md {} [{}]: a folded request is deleted once the spec says the result", r.id, r.status));
        }
    }
    for p in crate::glossary::project_problems(project, root) {
        v.push(format!("glossary {}: {}", p.file, p.msg));
    }
    v
}

#[cfg(test)]
mod tests {
    #[test]
    fn hand_measured_steps_are_named() {
        let d = std::env::temp_dir().join(format!("tfa_hm_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let a = d.join("19_regs.py");
        std::fs::write(&a, "cap = 16384 // (5 * 32)\nprint('regs', cap)\n").unwrap();
        assert_eq!(super::hand_measured(&a).as_deref(), Some("16384"));
        std::fs::write(&a, "regs = 96\nprint('PASS (tfa sol)', regs)\n").unwrap();
        assert_eq!(super::hand_measured(&a).as_deref(), Some("regs"));
        let cg = d.join("20_rs");
        std::fs::create_dir_all(cg.join("src")).unwrap();
        std::fs::write(cg.join("Cargo.toml"), "[package]\nname = \"x\"\n").unwrap();
        std::fs::write(cg.join("src/main.rs"), "fn main() { let spills = 0; assert!(spills == 0); }\n").unwrap();
        assert_eq!(super::hand_measured(&cg).as_deref(), Some("spills"));
        std::fs::write(&a, "import atexit\natexit.register(print)\n").unwrap();
        assert_eq!(super::hand_measured(&a), None);
        std::fs::write(&a, "import json\nr = json.load(open('.tfa/native/resources.json'))\nprint(r['rollout']['regs'] <= 96)\n").unwrap();
        assert_eq!(super::hand_measured(&a), None);
        std::fs::write(&a, "print(sum([1, 2]) == 3)\n").unwrap();
        assert_eq!(super::hand_measured(&a), None);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn history_words_skip_identifiers() {
        let d = std::env::temp_dir().join(format!("tfa_hist_{}", std::process::id()));
        let r = super::residue(&d, "- ratio uses old_logp and `old`\n", None);
        assert!(r.iter().all(|x| !x.contains("history word")), "{r:?}");
        let r = super::residue(&d, "## Rounds\n- round 3 dropped the old layout\n", None);
        assert!(r.iter().all(|x| !x.contains("history word")), "the round log is history by design: {r:?}");
        let r = super::residue(&d, "- the old design\n", None);
        assert!(r.iter().any(|x| x.contains("history word")), "{r:?}");
    }
    #[test]
    fn claims_name_steps() {
        let c = super::claims("## Design\n- [claim S-3] tile fits smem (spec/steps/03_tile.py, spec/steps/04_x/)\n- plain bullet\n* [claim S-4] no step\n");
        assert_eq!(c.len(), 2);
        assert_eq!(c[0].id, "S-3");
        assert_eq!(c[0].steps, vec!["spec/steps/03_tile.py", "spec/steps/04_x"]);
        assert!(c[1].steps.is_empty());
    }
}
