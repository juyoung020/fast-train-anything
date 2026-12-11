//! `tfa native lint` — Task E4. Interface: skills/training-fast-anything/interfaces.md.
//!
//! Dependence only (no word bans; unfinished code is caught by the verifier's sentinels):
//! - `spawns-python`: starting a Python process from native code
//! - `links-framework`: depending on / linking / including an ML framework or external physics engine
//!   (Cargo.toml deps, build.rs link lines, includes and `use`s)
//! - `reads-reference`: naming `FTA_REFERENCE_ROOT` or the reference directory itself
//! - `reads-truth`: naming the baseline truth (`.tfa/baseline`, `truth/`, `truth_lowp`, `heldout`)
//!
//! Comment-only lines are skipped. `target/` is skipped, and so is the vendored `fta-core/`: it is the
//! plugin's own code (identical copy, edits blocked by the hook); its replay path legitimately reads the
//! recorded boundary tensors `tfa verify` stages under `verify_in/replay/truth`. Lint is for agent code.
use crate::audit_types::{Lint, LintHit, PassFail};
use crate::native_cli::{Env, NativeLintArgs};
use crate::unit::Outcome;
use crate::util::Res;
use regex::Regex;
use serde_json::json;
use std::path::{Path, PathBuf};

const EXTS: &[&str] = &["rs", "toml", "cu", "cuh", "c", "cc", "cpp", "h", "hpp", "py", "sh", "ps1", "bat", "cmake", "txt", "yaml", "json"];

/// Frameworks and engines a native rebuild must not depend on.
const FRAMEWORKS: &str = r"torch|tch|torch-sys|libtorch|c10|aten|pyo3|cpython|python3?|numpy|jax|xla|tensorflow|tflite|onnxruntime|ort|candle(-core|-nn)?|burn|dfdx|mujoco|mujoco-rs|mjx|isaac(gym|sim|lab)?|brax|physx|bullet|pybullet|warp-lang|genesis|gymnasium|gym";

struct Rules {
    python: Regex,
    dep: Regex,
    link: Regex,
    include: Regex,
    reference: Regex,
    truth: Regex,
}

fn rules() -> Rules {
    Rules {
        python: Regex::new(r#"(?i)(Command::new\s*\(\s*"(python[0-9.]*|py|pythonw)(\.exe)?"|\b(system|popen|_popen|execvp?|execlp?|spawnl?p?|CreateProcess[AW]?)\s*\(\s*"[^"]*\bpython|\bsubprocess\.|^\s*#!.*python|\bpython[0-9.]*(\.exe)?\s+\S+\.py\b)"#).unwrap(),
        dep: Regex::new(&format!(r#"(?i)^\s*["']?({FRAMEWORKS})["']?\s*=|^\s*\[(target\..*\.)?dependencies\.({FRAMEWORKS})\]"#)).unwrap(),
        link: Regex::new(&format!(r#"(?i)rustc-link-(lib|search)[^"]*?\b({FRAMEWORKS}|torch_cuda|torch_cpu)\b|rustc-link-search=.*(site-packages|libtorch|mujoco)"#)).unwrap(),
        include: Regex::new(r#"(?i)#\s*include\s*[<"](torch/|ATen/|c10/|Python\.h|pybind11|mujoco|mjx|tensorflow|onnxruntime|PxPhysics|btBullet)|^\s*(pub\s+)?(use|extern crate)\s+(tch|torch_sys|pyo3|candle_core|candle_nn|ort|tensorflow|mujoco|burn|dfdx)\b|^\s*(import|from)\s+(torch|jax|numpy|tensorflow|mujoco|gymnasium|gym)\b"#).unwrap(),
        reference: Regex::new(r"FTA_REFERENCE_ROOT").unwrap(),
        truth: Regex::new(r#"\.tfa[/\\]+baseline|(^|[^\w])(truth|truth_lowp|heldout)([/\\]|\.safetensors|"|'|$)"#).unwrap(),
    }
}

fn is_comment(l: &str) -> bool {
    let t = l.trim_start();
    t.starts_with("//") || t.starts_with("/*") || t.starts_with("* ") || t == "*" || t.starts_with("*/") || (t.starts_with('#') && !t.starts_with("#include") && !t.starts_with("# include") && !t.starts_with("#!") && !t.starts_with("#["))
}

fn walk(d: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(d) else { return };
    for e in rd.flatten() {
        let p = e.path();
        let n = e.file_name().to_string_lossy().to_string();
        if p.is_dir() {
            if n != "target" && n != ".git" && n != "verify_out" && n != "verify_in" && n != "fta-core" {
                walk(&p, out);
            }
        } else if p.extension().and_then(|x| x.to_str()).is_some_and(|x| EXTS.contains(&x.to_ascii_lowercase().as_str())) || n == "run" {
            out.push(p);
        }
    }
}

/// Lint `dir` (only files under `only`, if given). `reference_root`: the reference directory, if known.
pub fn lint(dir: &Path, only: &[PathBuf], reference_root: Option<&Path>) -> Lint {
    let r = rules();
    let refs: Vec<String> = reference_root
        .into_iter()
        .flat_map(|p| {
            let s = p.to_string_lossy().to_string();
            let c = std::fs::canonicalize(p).map(|c| c.to_string_lossy().trim_start_matches(r"\\?\").to_string()).ok();
            [Some(s), c].into_iter().flatten()
        })
        .filter(|s| s.len() > 3)
        .flat_map(|s| [s.replace('\\', "/"), s.replace('/', "\\")])
        .collect();
    let mut files = vec![];
    walk(dir, &mut files);
    files.sort();
    let mut hits = vec![];
    for f in files {
        let rel = f.strip_prefix(dir).unwrap_or(&f).to_string_lossy().replace('\\', "/");
        if !only.is_empty() && !only.iter().any(|o| rel.starts_with(o.to_string_lossy().replace('\\', "/").trim_end_matches('/'))) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&f) else { continue };
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        let manifest = name == "Cargo.toml";
        let lowered_rel = rel.to_ascii_lowercase();
        if lowered_rel.ends_with(".py") {
            hits.push(LintHit { file: rel.clone(), line: 1, rule: "spawns-python".into(), text: "python source inside the native tree".into() });
        }
        for (i, line) in text.lines().enumerate() {
            if is_comment(line) {
                continue;
            }
            let mut rule = None;
            if r.python.is_match(line) {
                rule = Some("spawns-python");
            } else if (manifest && r.dep.is_match(line)) || r.link.is_match(line) || r.include.is_match(line) {
                rule = Some("links-framework");
            } else if r.reference.is_match(line) || refs.iter().any(|s| line.contains(s.as_str())) {
                rule = Some("reads-reference");
            } else if r.truth.is_match(line) {
                rule = Some("reads-truth");
            }
            if let Some(rule) = rule {
                hits.push(LintHit { file: rel.clone(), line: i as u32 + 1, rule: rule.into(), text: line.trim().chars().take(200).collect() });
            }
        }
    }
    Lint { verdict: if hits.is_empty() { PassFail::Pass } else { PassFail::Fail }, hits }
}

pub fn run(env: &Env, a: &NativeLintArgs) -> Res<Outcome> {
    let dir = env.path(&a.dir);
    if !dir.is_dir() {
        return Err(format!("{}: no such directory", dir.display()));
    }
    let rr = std::env::var_os("FTA_REFERENCE_ROOT").map(PathBuf::from);
    let l = lint(&dir, &a.only, rr.as_deref());
    l.save(&env.path(&a.out))?;
    let mut t = if l.hits.is_empty() { format!("lint: PASS {}\n", a.dir.display()) } else { format!("lint: FAIL {} hits -> {}\n", l.hits.len(), a.out.display()) };
    for h in l.hits.iter().take(9) {
        t += &format!("{:<16} {}:{}  {}\n", h.rule, h.file, h.line, h.text.chars().take(100).collect::<String>());
    }
    Ok(Outcome::new(if l.hits.is_empty() { "pass" } else { "fail" }, json!(l), t))
}
