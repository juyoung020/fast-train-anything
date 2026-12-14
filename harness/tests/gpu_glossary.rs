use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn glossary() -> String {
    std::fs::read_to_string(root().join("skills/training-fast-anything/GLOSSARY.md")).unwrap()
}

fn sources(dir: &Path, out: &mut String) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        let n = e.file_name().to_string_lossy().to_string();
        if p.is_dir() {
            if n != "target" && n != ".git" {
                sources(&p, out);
            }
        } else if n.ends_with(".rs") {
            out.push_str(&std::fs::read_to_string(&p).unwrap_or_default());
        }
    }
}

fn has_word(hay: &str, w: &str) -> bool {
    let word = |c: char| c.is_alphanumeric() || c == '_' || c == '.';
    hay.match_indices(w).any(|(i, _)| !hay[..i].ends_with(word) && !hay[i + w.len()..].starts_with(word))
}

#[test]
fn gpu_basics_fit_the_prompt() {
    let b = tfa::agent_native::gpu_basics(&root());
    assert_eq!(b.lines().filter(|l| l.starts_with('B')).count(), 11, "{b}");
    assert_eq!(b.lines().filter(|l| l.starts_with('P')).count(), 7, "{b}");
    assert!(b.len() < 2048, "{} bytes", b.len());
    assert!(!b.contains("Check:"));
}

#[test]
fn hardware_terms_name_emitted_fields() {
    let g = glossary();
    let sec = tfa::glossary::section(&g, Some("GPU hardware terms"));
    let mut all = String::new();
    sources(&root().join("harness/src"), &mut all);
    sources(&root().join("tools"), &mut all);
    let emitter = |file: &str| -> Option<String> {
        let f = match file {
            "gap.json" => "gap.rs",
            "sol.json" => "sol.rs",
            "resources.json" => "ptxas.rs",
            _ => return None,
        };
        std::fs::read_to_string(root().join("harness/src").join(f)).ok()
    };
    let ident = regex::Regex::new(r"^[A-Za-z_][A-Za-z0-9_.]*$").unwrap();
    let tick = regex::Regex::new(r"`([^`]+)`(?: \(`([^`]+)`\))?").unwrap();
    let mut terms = 0;
    let mut bad = vec![];
    for l in sec.iter().filter(|l| l.starts_with("**")) {
        terms += 1;
        let body = l.split_once(':').map(|x| x.1).unwrap_or("");
        let mut fields = vec![];
        for c in tick.captures_iter(body) {
            let f = c[1].to_string();
            if !ident.is_match(&f) || f.ends_with(".json") {
                continue;
            }
            fields.push(f.clone());
            let src = c.get(2).and_then(|m| emitter(m.as_str())).unwrap_or_else(|| all.clone());
            if !has_word(&src, &f) {
                bad.push(format!("{}: field `{f}` is not emitted by {}", l.split("**").nth(1).unwrap_or(""), c.get(2).map(|m| m.as_str()).unwrap_or("any tool")));
            }
        }
        if fields.is_empty() {
            bad.push(format!("{l}: names no field"));
        }
    }
    assert!(terms >= 20, "{terms} hardware terms");
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn optimization_order_has_seven_items() {
    let g = glossary();
    let ps: Vec<&str> = tfa::glossary::section(&g, Some("GPU optimization order")).into_iter().filter(|l| l.starts_with("- P")).collect();
    assert_eq!(ps.len(), 7);
}
