use crate::native_cli::{paths, Env};
use crate::spec_types::Spec;
use crate::util::Outcome;
use crate::util::Res;
use serde_json::json;
use std::path::Path;

const SECTIONS: &[&str] = &["Glossary", "Blocking unknowns", "Design", "Kernel slots", "Change requests", "Measurements", "Rounds"];

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Lang {
    Rust,
    Native,
    Python,
}

pub fn detect(project: &Path) -> Lang {
    let has = |n: &str| project.join(n).exists();
    if has("Cargo.toml") {
        return Lang::Rust;
    }
    if has("CMakeLists.txt") || has("Makefile") || has("meson.build") || has("build.ninja") {
        return Lang::Native;
    }
    let mut native = 0;
    let mut py = 0;
    if let Ok(rd) = std::fs::read_dir(project) {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().to_lowercase();
            if [".sln", ".vcxproj", ".cu", ".cpp", ".cc", ".c", ".h", ".hpp"].iter().any(|x| n.ends_with(x)) {
                native += 1;
            }
            if n.ends_with(".py") || n == "pyproject.toml" || n == "setup.py" || n == "requirements.txt" {
                py += 1;
            }
        }
    }
    if native > 0 && native >= py { Lang::Native } else if py > 0 { Lang::Python } else { Lang::Native }
}

fn write_new(p: &Path, s: &str, made: &mut Vec<String>, project: &Path) -> Res {
    if p.exists() {
        return Ok(());
    }
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    std::fs::write(p, s).map_err(|e| format!("{}: {e}", p.display()))?;
    made.push(p.strip_prefix(project).unwrap_or(p).display().to_string().replace('\\', "/"));
    Ok(())
}

fn step0(project: &Path, lang: Lang, made: &mut Vec<String>) -> Res<String> {
    let dir = project.join(paths::SPEC_STEPS);
    if let Ok(rd) = std::fs::read_dir(&dir) {
        if let Some(e) = rd.flatten().find(|e| e.file_name().to_string_lossy().starts_with("00_contract_check")) {
            return Ok(format!("{}/{}", paths::SPEC_STEPS, e.file_name().to_string_lossy()));
        }
    }
    match lang {
        Lang::Rust => {
            let d = dir.join("00_contract_check");
            write_new(&d.join("Cargo.toml"), "[package]\nname = \"step_00_contract_check\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[workspace]\n", made, project)?;
            write_new(&d.join("src/main.rs"), "fn main() {\n    let s = std::process::Command::new(\"tfa\").args([\"contract\", \"check\"]).status().expect(\"tfa on PATH\");\n    std::process::exit(s.code().unwrap_or(1));\n}\n", made, project)?;
            Ok(format!("{}/00_contract_check", paths::SPEC_STEPS))
        }
        Lang::Python => {
            write_new(&dir.join("00_contract_check.py"), "import subprocess, sys\nsys.exit(subprocess.call([\"tfa\", \"contract\", \"check\"]))\n", made, project)?;
            Ok(format!("{}/00_contract_check.py", paths::SPEC_STEPS))
        }
        Lang::Native if cfg!(windows) => {
            write_new(&dir.join("00_contract_check.cmd"), "@tfa contract check\r\n@exit /b %ERRORLEVEL%\r\n", made, project)?;
            Ok(format!("{}/00_contract_check.cmd", paths::SPEC_STEPS))
        }
        Lang::Native => {
            write_new(&dir.join("00_contract_check.sh"), "#!/bin/sh\nexec tfa contract check\n", made, project)?;
            Ok(format!("{}/00_contract_check.sh", paths::SPEC_STEPS))
        }
    }
}

fn seed_terms(project: &Path) -> Vec<String> {
    let Ok(s) = Spec::load(&project.join(paths::SPEC)) else { return vec![] };
    let mut v = vec![];
    if !s.step_unit.is_empty() {
        v.push(format!("**{}**: one measured training step ({} env steps). _Avoid_: ", s.step_unit, s.env_per_step));
    }
    for f in &s.step_fns {
        v.push(format!("**{}**: reference function, called per {}; define what one call computes. _Avoid_: ", f.name, f.clock));
    }
    for d in s.dims.keys() {
        v.push(format!("**{d}**: size; define what it counts. _Avoid_: "));
    }
    for t in &s.state {
        v.push(format!("**{}**: persistent state ({}); define units and scale (raw or scaled). _Avoid_: ", t.name, t.role.as_deref().unwrap_or("state")));
    }
    v
}

pub fn bootstrap(project: &Path) -> Res<Vec<String>> {
    let mut made = vec![];
    let lang = detect(project);
    let step = step0(project, lang, &mut made)?;
    let spec = project.join(paths::SPEC_DOC);
    let mut md = std::fs::read_to_string(&spec).unwrap_or_default();
    let before = md.clone();
    if md.trim().is_empty() {
        md = crate::glossary::SPEC_SKELETON.replace("spec/steps/00_contract_check.py", &step);
    }
    for s in SECTIONS {
        if !md.lines().any(|l| l.strip_prefix("## ").is_some_and(|h| h.trim().eq_ignore_ascii_case(s))) {
            md = crate::glossary::append_to_section(&md, s, "");
        }
    }
    if crate::glossary::section(&md, Some("Glossary")).iter().all(|l| l.trim().is_empty()) {
        let seeds = seed_terms(project);
        if !seeds.is_empty() {
            md = crate::glossary::replace_section(&md, "Glossary", &seeds.join("\n\n"));
        }
    }
    if md != before {
        std::fs::write(&spec, &md).map_err(|e| format!("{}: {e}", spec.display()))?;
        made.push(if before.is_empty() { "SPEC.md".into() } else { "SPEC.md (merged sections)".into() });
    }
    write_new(&project.join(".tfa/no_comments.txt"), "native\n", &mut made, project)?;
    Ok(made)
}

pub fn run(env: &Env) -> Res<Outcome> {
    let made = bootstrap(&env.project)?;
    let lang = detect(&env.project);
    let text = if made.is_empty() { "bootstrap: already set up (SPEC.md, spec/steps, glossary, no-comments lint)".to_string() } else { format!("bootstrap ({lang:?}): {}", made.join(", ")) };
    Ok(Outcome::info(json!({"created": made, "lang": format!("{lang:?}")}), text))
}

#[cfg(test)]
mod tests {
    #[test]
    fn idempotent_and_merging() {
        let d = std::env::temp_dir().join(format!("tfa_boot_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("train.py"), "x=1\n").unwrap();
        std::fs::write(d.join("SPEC.md"), "# mine\n\n## Design\n\nkeep me\n").unwrap();
        let a = super::bootstrap(&d).unwrap();
        assert!(!a.is_empty());
        let md = std::fs::read_to_string(d.join("SPEC.md")).unwrap();
        assert!(md.contains("keep me") && md.contains("## Change requests"));
        assert!(d.join("spec/steps/00_contract_check.py").exists());
        assert!(super::bootstrap(&d).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }
}
