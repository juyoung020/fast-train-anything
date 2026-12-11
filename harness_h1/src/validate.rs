use crate::model::*;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

pub struct Report {
    pub errors: usize,
    pub warnings: usize,
}

pub fn run(root: &Path, strict: bool, quiet: bool) -> Report {
    let vocab = load_vocab(root);
    let known = known_ids(root);
    let set = |v: &Vec<String>| v.iter().cloned().collect::<BTreeSet<_>>();
    let (rel, prec, vk, dom, cat, bot) = (
        set(&vocab.relevance),
        set(&vocab.precision),
        set(&vocab.verification_kinds),
        set(&vocab.domains),
        set(&vocab.categories),
        set(&vocab.bottlenecks),
    );
    let mut errors = 0usize;
    let mut warnings = 0usize;
    let mut seen = BTreeSet::new();

    for l in load_records(root) {
        let fname = l.file.file_stem().unwrap().to_string_lossy().to_string();
        let mut es: Vec<String> = vec![];
        let mut ws: Vec<String> = vec![];
        match &l.rec {
            Err(e) => es.push(format!("YAML parse: {e}")),
            Ok(r) => {
                seen.insert(r.repo.clone());
                if r.repo.is_empty() || !r.repo.contains('/') {
                    es.push("repo missing or not owner/name".into());
                } else if file_key(&r.repo) != fname {
                    es.push(format!("file name should be {}.yaml", file_key(&r.repo)));
                }
                match r.commit.as_deref() {
                    Some(c) if c.len() == 40 && c.chars().all(|x| x.is_ascii_hexdigit()) => {}
                    _ => es.push("commit must be a 40-hex sha".into()),
                }
                match r.relevance.as_deref() {
                    Some(x) if rel.contains(x) => {}
                    other => es.push(format!("relevance {:?} not in vocab", other)),
                }
                if r.domains.is_empty() {
                    es.push("domains empty".into());
                }
                for d in &r.domains {
                    if !dom.contains(d) {
                        es.push(format!("unknown domain '{d}'"));
                    }
                }
                if r.summary.as_deref().unwrap_or("").trim().is_empty() {
                    ws.push("summary missing".into());
                }
                for (i, c) in r.speed_claims.iter().enumerate() {
                    if c.quote.as_deref().unwrap_or("").is_empty() {
                        es.push(format!("speed_claims[{i}] quote missing"));
                    }
                    if let Some(p) = &c.precision {
                        if !prec.contains(p) {
                            es.push(format!("speed_claims[{i}] precision '{p}' not in vocab"));
                        }
                    }
                }
                let mut ids = BTreeSet::new();
                for (i, t) in r.techniques.iter().enumerate() {
                    let tag = format!("techniques[{i}] {}", t.id);
                    if !is_kebab(&t.id) {
                        es.push(format!("{tag}: id must be kebab-case"));
                    }
                    if !ids.insert(t.id.clone()) {
                        ws.push(format!("{tag}: duplicate id in this repo"));
                    }
                    match t.category.as_deref() {
                        Some(c) if cat.contains(c) => {}
                        other => es.push(format!("{tag}: category {:?} not in vocab", other)),
                    }
                    for b in &t.bottlenecks {
                        if !bot.contains(b) {
                            es.push(format!("{tag}: unknown bottleneck '{b}'"));
                        }
                    }
                    if t.evidence.iter().all(|e| e.path.as_deref().unwrap_or("").is_empty()) {
                        es.push(format!("{tag}: evidence path required"));
                    }
                    let is_new = t.new.unwrap_or(false);
                    if !known.contains(&t.id) && !is_new {
                        ws.push(format!("{tag}: id not in TECHNIQUES.md and new != true"));
                    }
                    if known.contains(&t.id) && is_new {
                        ws.push(format!("{tag}: marked new but already in TECHNIQUES.md"));
                    }
                    if t.training_use.as_deref().unwrap_or("").is_empty() {
                        ws.push(format!("{tag}: training_use missing"));
                    }
                }
                for (i, v) in r.verification.iter().enumerate() {
                    match v.kind.as_deref() {
                        Some(k) if vk.contains(k) => {}
                        other => es.push(format!("verification[{i}] kind {:?} not in vocab", other)),
                    }
                }
                if r.relevance.as_deref() == Some("core") && r.techniques.is_empty() {
                    ws.push("relevance core but no techniques".into());
                }
                let md = root.join("analyses").join(format!("{fname}.md"));
                if !md.exists() {
                    ws.push("analyses/<name>.md missing".into());
                }
            }
        }
        errors += es.len();
        warnings += ws.len();
        if !quiet && (!es.is_empty() || (strict && !ws.is_empty())) {
            println!("== {}", l.file.display());
            for e in &es {
                println!("  E {e}");
            }
            if strict {
                for w in &ws {
                    println!("  W {w}");
                }
            }
        }
    }

    // coverage against the target list
    let mut lists = vec![root.join("work").join("all_repos.txt")];
    if let Ok(it) = fs::read_dir(root.join("work").join("expand")) {
        let mut v: Vec<_> = it.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().map_or(false, |x| x == "txt")).collect();
        v.sort();
        lists.extend(v);
    }
    let joined: String = lists.iter().filter_map(|p| fs::read_to_string(p).ok()).collect::<Vec<_>>().join("\n");
    if !joined.is_empty() {
        let s = joined;
        let mut want: Vec<&str> = s.lines().map(str::trim).filter(|x| x.contains('/') && !x.starts_with('#')).collect();
        want.sort();
        want.dedup();
        let missing: Vec<&&str> = want.iter().filter(|w| !seen.contains(**w)).collect();
        println!(
            "coverage: {}/{} repos have records{}",
            want.len() - missing.len(),
            want.len(),
            if missing.is_empty() { String::new() } else { format!(" (missing {})", missing.len()) }
        );
        if strict {
            for m in missing {
                println!("  missing {m}");
            }
        }
    }
    println!("errors: {errors}  warnings: {warnings}");
    Report { errors, warnings }
}
