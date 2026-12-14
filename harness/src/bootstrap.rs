use crate::native_cli::{paths, Env};
use crate::spec_types::Spec;
use crate::util::Outcome;
use crate::util::Res;
use serde_json::json;
use std::path::Path;

const SECTIONS: &[&str] = &["Glossary", "Blocking unknowns", "Design", "Kernel slots", "Change requests", "Measurements", "Rounds"];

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
    let spec = project.join(paths::SPEC_DOC);
    let mut md = std::fs::read_to_string(&spec).unwrap_or_default();
    let before = md.clone();
    if md.trim().is_empty() {
        md = crate::glossary::SPEC_SKELETON.to_string();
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
    let text = if made.is_empty() { "bootstrap: already set up (SPEC.md, glossary, no-comments lint)".to_string() } else { format!("bootstrap: {}", made.join(", ")) };
    Ok(Outcome::info(json!({"created": made}), text))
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
        assert!(!d.join("spec").exists());
        assert!(super::bootstrap(&d).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }
}
