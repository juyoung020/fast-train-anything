use crate::model::*;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

pub struct Report {
    pub errors: usize,
    pub warnings: usize,
    /// the report, line by line
    pub lines: Vec<String>,
}

/// Why an evidence path is malformed, if it is. Repo records: a path inside the repo (no URL, no
/// `..`, no `#L` anchor). Document records: an http(s) URL.
pub fn bad_path(p: &str, doc: bool) -> Option<&'static str> {
    if doc {
        return (!is_url(p)).then_some("a document source's evidence must be a URL");
    }
    if is_url(p) {
        return None; // external document cited from a repo record: linked as is
    }
    if p.contains("://") {
        return Some("URL glued into a path");
    }
    if p.split('/').any(|s| s == "..") {
        return Some("`..` escapes the repo");
    }
    if p.contains("#L") {
        return Some("line anchor in path (use `lines:`)");
    }
    None
}

/// ontology/ALIASES.md: old id -> canonical id.
pub fn aliases(root: &Path) -> std::collections::BTreeMap<String, String> {
    fs::read_to_string(root.join("ontology").join("ALIASES.md"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let c: Vec<&str> = l.trim().strip_prefix('|')?.strip_suffix('|')?.split('|').map(str::trim).collect();
            (c.len() == 2 && is_kebab(c[0]) && is_kebab(c[1])).then(|| (c[0].to_string(), c[1].to_string()))
        })
        .collect()
}

pub fn run(root: &Path, strict: bool, quiet: bool) -> Report {
    let r = collect(root, strict, quiet);
    for l in &r.lines {
        println!("{l}");
    }
    r
}

/// Same checks as `run`, output collected instead of printed.
pub fn collect(root: &Path, strict: bool, quiet: bool) -> Report {
    let mut out: Vec<String> = Vec::new();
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
    let canon = canonical(root);
    let mut cat_drift = 0usize;
    let mut used_ids = BTreeSet::new();
    let aliases = aliases(root);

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
                match r.source_kind.as_deref() {
                    None | Some("repo") => match r.commit.as_deref() {
                        Some(c) if c.chars().all(|x| x == '0') => es.push("commit is a placeholder (all zeros): pin the real commit, or mark the record `source_kind: doc`".into()),
                        Some(c) if c.len() == 40 && c.chars().all(|x| x.is_ascii_hexdigit()) => {}
                        _ => es.push("commit must be a 40-hex sha".into()),
                    },
                    Some("doc") => {
                        if r.commit.is_some() {
                            es.push("source_kind doc: no commit (a document has none; do not fake one)".into());
                        }
                        if !r.url.as_deref().map(is_url).unwrap_or(false) {
                            es.push("source_kind doc: url must be the document URL".into());
                        }
                    }
                    Some(o) => es.push(format!("source_kind '{o}': expected repo | doc")),
                }
                if let Some(u) = r.url.as_deref() {
                    if !r.is_doc() && !u.starts_with(&format!("https://github.com/{}", r.repo)) && u.contains("github.com") {
                        ws.push(format!("url {u} does not match repo {}", r.repo));
                    }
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
                    used_ids.insert(t.id.clone());
                    if let Some(c) = aliases.get(&t.id) {
                        es.push(format!("{tag}: old id (ontology/ALIASES.md) — use `{c}`"));
                    }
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
                    for e in &t.evidence {
                        let p = e.path.as_deref().unwrap_or("").trim();
                        if p.is_empty() {
                            continue;
                        }
                        if let Some(why) = bad_path(p, r.is_doc()) {
                            es.push(format!("{tag}: evidence path `{p}`: {why}"));
                        }
                    }
                    if let (Some(c), Some((cc, _))) = (t.category.as_deref(), canon.get(&t.id)) {
                        if c != cc {
                            cat_drift += 1;
                        }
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
                if analysis_rel(root, &fname).is_none() {
                    ws.push(format!("analyses/{fname}.md (or analyses/{fname}-*.md for a split document) missing"));
                }
            }
        }
        errors += es.len();
        warnings += ws.len();
        if !quiet && (!es.is_empty() || (strict && !ws.is_empty())) {
            out.push(format!("== {}", l.file.display()));
            for e in &es {
                out.push(format!("  E {e}"));
            }
            if strict {
                for w in &ws {
                    out.push(format!("  W {w}"));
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
        out.push(format!(
            "coverage: {}/{} repos have records{}",
            want.len() - missing.len(),
            want.len(),
            if missing.is_empty() { String::new() } else { format!(" (missing {})", missing.len()) }
        ));
        if strict {
            for m in missing {
                out.push(format!("  missing {m}"));
            }
        }
    }
    if cat_drift > 0 {
        out.push(format!("note: {cat_drift} technique entries carry a category other than the catalog's (ontology/TECHNIQUES.md wins)"));
    }
    let orphans: Vec<&String> = canon.keys().filter(|k| !used_ids.contains(*k)).collect();
    if !orphans.is_empty() {
        out.push(format!("note: {} catalog ids without evidence in any record: {}", orphans.len(), orphans.iter().take(10).map(|s| s.as_str()).collect::<Vec<_>>().join(", ")));
    }
    out.push(format!("errors: {errors}  warnings: {warnings}"));
    Report { errors, warnings, lines: out }
}
