use crate::contract_types::Contract;
use crate::native_cli::{paths, Env};
use crate::util::Outcome;
use crate::util::Res;
use serde::Serialize;
use serde_json::json;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Term {
    pub term: String,
    pub avoid: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Hit {
    pub file: String,
    pub word: String,
    pub term: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChangeRequest {
    pub id: String,
    pub status: String,
    pub text: String,
}

pub fn section<'a>(md: &'a str, name: Option<&str>) -> Vec<&'a str> {
    let Some(name) = name else { return md.lines().collect() };
    let mut on = false;
    let mut v = vec![];
    for l in md.lines() {
        if let Some(h) = l.strip_prefix("## ") {
            on = h.trim().eq_ignore_ascii_case(name);
            continue;
        }
        if on {
            v.push(l);
        }
    }
    v
}

pub fn parse_terms(lines: &[&str]) -> Vec<Term> {
    let mut out: Vec<Term> = vec![];
    for l in lines {
        let t0 = l.trim().trim_start_matches(['-', ' ']);
        if let Some(rest) = t0.strip_prefix("**") {
            if let Some(end) = rest.find("**") {
                let term = rest[..end].trim().to_string();
                let mut after = rest[end + 2..].trim_start();
                if after.starts_with("{#") {
                    after = after.find('}').map(|i| after[i + 1..].trim_start()).unwrap_or(after);
                }
                if !term.is_empty() && after.starts_with(':') {
                    out.push(Term { term, avoid: vec![] });
                }
            }
        }
        if let Some(i) = l.find("_Avoid_:") {
            if let Some(last) = out.last_mut() {
                let list = l[i + 8..].trim().trim_end_matches('.');
                last.avoid.extend(list.split(',').map(|w| w.trim().trim_matches(['"', '`', '\'']).to_lowercase()).filter(|w| !w.is_empty()));
            }
        }
    }
    out
}

pub fn fta_glossary(root: &Path) -> Vec<Term> {
    let t = std::fs::read_to_string(root.join("skills/training-fast-anything/GLOSSARY.md")).unwrap_or_default();
    parse_terms(&section(&t, None))
}

pub fn project_glossary(project: &Path) -> Vec<Term> {
    let t = std::fs::read_to_string(project.join(paths::SPEC_DOC)).unwrap_or_default();
    parse_terms(&section(&t, Some("Glossary")))
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn find_word(hay: &str, w: &str) -> bool {
    let mut from = 0;
    while let Some(i) = hay[from..].find(w) {
        let s = from + i;
        let e = s + w.len();
        let before = hay[..s].chars().next_back().map_or(true, |c| !is_word(c));
        let after = hay[e..].chars().next().map_or(true, |c| !is_word(c));
        if before && after {
            return true;
        }
        from = s + w.len().max(1);
        while !hay.is_char_boundary(from) {
            from += 1;
        }
    }
    false
}

pub fn scan(text: &str, terms: &[Term]) -> Vec<(String, String)> {
    let mut hay = text.to_lowercase().replace('`', " ");
    let mut names: Vec<String> = terms.iter().map(|t| t.term.to_lowercase()).collect();
    names.sort_by_key(|n| std::cmp::Reverse(n.len()));
    for n in &names {
        hay = hay.replace(n.as_str(), &" ".repeat(n.len()));
    }
    let mut out = vec![];
    for t in terms {
        for w in &t.avoid {
            if find_word(&hay, w) && !out.iter().any(|(x, _): &(String, String)| x == w) {
                out.push((w.clone(), t.term.clone()));
            }
        }
    }
    out
}

pub fn contract_texts(c: &Contract) -> Vec<(String, String)> {
    let mut v = vec![];
    for b in &c.buffers {
        for (f, x) in [("doc", &b.doc), ("units", &b.units)] {
            if let Some(x) = x {
                v.push((format!("buffers.{}.{f}", b.name), x.clone()));
            }
        }
    }
    for k in &c.kernels {
        if let Some(x) = &k.doc {
            v.push((format!("kernels.{}.doc", k.name), x.clone()));
        }
    }
    for f in &c.flags {
        if let Some(x) = &f.doc {
            v.push((format!("flags.{}.doc", f.name), x.clone()));
        }
    }
    for u in &c.unknowns {
        v.push((format!("unknowns.{}", u.name), format!("{} {}", u.decides, u.value.clone().unwrap_or_default())));
    }
    v
}

fn doc_texts(project: &Path) -> Vec<(String, String)> {
    let mut v = vec![];
    if let Ok(t) = std::fs::read_to_string(project.join(paths::SPEC_DOC)) {
        let mut on = true;
        let body: Vec<&str> = t.lines().filter(|l| {
            if let Some(h) = l.strip_prefix("## ") {
                on = !["glossary", "kernel slots", "measurements"].contains(&h.trim().to_lowercase().as_str());
            }
            on
        }).collect();
        v.push((paths::SPEC_DOC.to_string(), body.join("\n")));
    }
    if let Ok(rd) = std::fs::read_dir(project.join(".tfa/baseline/spec.d")) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().is_some_and(|x| x == "md") {
                if let Ok(t) = std::fs::read_to_string(&p) {
                    v.push((format!(".tfa/baseline/spec.d/{}", e.file_name().to_string_lossy()), t));
                }
            }
        }
    }
    v
}

pub fn check_contract(c: &Contract, _cpath: &Path, project: &Path, root: &Path) -> Vec<Hit> {
    let mut terms = fta_glossary(root);
    terms.extend(project_glossary(project));
    let mut out = vec![];
    for (file, text) in contract_texts(c).into_iter().map(|(f, t)| (format!("contract {f}"), t)).chain(doc_texts(project)) {
        for (word, term) in scan(&text, &terms) {
            out.push(Hit { file: file.clone(), word, term });
        }
    }
    out
}

pub fn change_requests(md: &str) -> Vec<ChangeRequest> {
    let mut v = vec![];
    for l in md.lines() {
        let t = l.trim().trim_start_matches(['-', '*', ' ']);
        let Some(rest) = t.strip_prefix("CR-") else { continue };
        let id_end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
        if id_end == 0 {
            continue;
        }
        let after = rest[id_end..].trim_start();
        let (status, text) = match after.strip_prefix('[').and_then(|a| a.split_once(']')) {
            Some((s, t)) => (s.trim().to_lowercase(), t.trim().to_string()),
            None => ("open".into(), after.to_string()),
        };
        v.push(ChangeRequest { id: format!("CR-{}", &rest[..id_end]), status, text });
    }
    v
}

pub fn append_to_section(md: &str, name: &str, body: &str) -> String {
    let lines: Vec<&str> = md.lines().collect();
    let start = lines.iter().position(|l| l.strip_prefix("## ").is_some_and(|h| h.trim().eq_ignore_ascii_case(name)));
    match start {
        None => {
            let mut s = md.trim_end().to_string();
            if !s.is_empty() {
                s.push_str("\n\n");
            }
            format!("{s}## {name}\n\n{}\n", body.trim_end())
        }
        Some(i) => {
            let end = lines[i + 1..].iter().position(|l| l.starts_with("## ")).map(|j| i + 1 + j).unwrap_or(lines.len());
            let mut cut = end;
            while cut > i + 1 && lines[cut - 1].trim().is_empty() {
                cut -= 1;
            }
            let mut v: Vec<String> = lines[..cut].iter().map(|s| s.to_string()).collect();
            v.push(body.trim_end().to_string());
            if end < lines.len() {
                v.push(String::new());
                v.extend(lines[end..].iter().map(|s| s.to_string()));
            }
            v.join("\n") + "\n"
        }
    }
}

pub fn replace_section(md: &str, name: &str, body: &str) -> String {
    let lines: Vec<&str> = md.lines().collect();
    let Some(i) = lines.iter().position(|l| l.strip_prefix("## ").is_some_and(|h| h.trim().eq_ignore_ascii_case(name))) else {
        return append_to_section(md, name, body);
    };
    let end = lines[i + 1..].iter().position(|l| l.starts_with("## ")).map(|j| i + 1 + j).unwrap_or(lines.len());
    let mut v: Vec<String> = lines[..=i].iter().map(|s| s.to_string()).collect();
    v.push(String::new());
    v.push(body.trim_end().to_string());
    if end < lines.len() {
        v.push(String::new());
        v.extend(lines[end..].iter().map(|s| s.to_string()));
    }
    v.join("\n") + "\n"
}

pub const SPEC_SKELETON: &str = "# SPEC\n\nThe one living spec of this project, for agents. Code carries no comments: every reason lives here, and every\nnormative claim is a bullet `- [claim S-<n>] ... (spec/steps/NN_name.py)` that names the step reproducing it.\nState only what is true now: replace or delete superseded text (git keeps history).\n`tfa spec check` runs every step. A change to behaviour or design updates this file and its steps first; the\ncontract (native/contract.yaml) and the code are then regenerated to match.\n\n## Glossary\n\n## Blocking unknowns\n\n## Design\n\n- [claim S-001] the contract passes `tfa contract check` (spec/steps/00_contract_check.py)\n\n## Kernel slots\n\n## Change requests\n\n## Measurements\n";

pub fn run_check(env: &Env, contract: &Path) -> Res<Outcome> {
    let root = env.plugin_root()?;
    let cpath = env.path(contract);
    let c = if cpath.exists() { Contract::load(&cpath)? } else { Contract::default() };
    let hits = check_contract(&c, &cpath, &env.project, &root);
    let n_proj = project_glossary(&env.project).len();
    let data = json!({"hits": hits, "fta_terms": fta_glossary(&root).len(), "project_terms": n_proj});
    if hits.is_empty() {
        let mut text = format!("PASS glossary  {} FTA terms, {} project terms", fta_glossary(&root).len(), n_proj);
        if n_proj == 0 {
            text += "\nnote: SPEC.md has no ## Glossary section (the planner writes the project's terms there)";
        }
        return Ok(Outcome::new("pass", data, text));
    }
    let mut lines = vec![format!("FAIL glossary  {} Avoid word(s)", hits.len())];
    for h in hits.iter().take(8) {
        lines.push(format!("  {}: `{}` -> say `{}`", h.file, h.word, h.term));
    }
    if hits.len() > 8 {
        lines.push(format!("  ... {} more (--json)", hits.len() - 8));
    }
    Ok(Outcome::new("fail", data, lines.join("\n")))
}

pub fn run_request(env: &Env, what: &str, why: &str, module: Option<&str>, kernel: Option<&str>) -> Res<Outcome> {
    let what = what.trim();
    if what.is_empty() {
        return Ok(Outcome::fail("empty request", "tfa contract request \"<contract change you need>\" --why \"<why the contract cannot be followed>\""));
    }
    let path = crate::hook::project_of(&env.project).unwrap_or(env.project.clone()).join(paths::SPEC_DOC);
    let md = std::fs::read_to_string(&path).unwrap_or_default();
    let n = change_requests(&md).iter().filter_map(|r| r.id[3..].parse::<u32>().ok()).max().unwrap_or(0) + 1;
    let module = module.map(String::from).or_else(|| std::env::var("FTA_MODULE").ok()).unwrap_or_default();
    let line = format!("- CR-{n} [open] module={module}{}: {what} — why: {}", kernel.map(|k| format!(" kernel={k}")).unwrap_or_default(), why.trim());
    let out = append_to_section(&md, "Change requests", &line);
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    std::fs::write(&path, out).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Outcome::info(json!({"id": format!("CR-{n}"), "spec": path.display().to_string()}),
        format!("recorded CR-{n} in {}: the planner folds it into the contract and the spec; implement the contract as it stands meanwhile or stop", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn terms_scan_and_requests() {
        let md = "## Glossary\n\n**Env step** {#env-step}: one physics tick.\n_Avoid_: tick, frame\n\n**Decision**: one policy query.\n_Avoid_: step\n\n## Design\nx";
        let t = parse_terms(&section(md, Some("Glossary")));
        assert_eq!(t.len(), 2);
        assert_eq!(t[0].avoid, vec!["tick", "frame"]);
        assert!(scan("one env step per decision", &t).is_empty());
        assert_eq!(scan("each tick the policy takes a step", &t).len(), 2);
        assert!(scan("ticks", &t).is_empty());
        let s = append_to_section("# S\n\n## Change requests\n\n- CR-1 [folded] a\n\n## M\n", "Change requests", "- CR-2 [open] b");
        let r = change_requests(&s);
        assert_eq!((r.len(), r[1].status.as_str()), (2, "open"));
        assert!(s.contains("- CR-2 [open] b\n\n## M"));
        assert!(append_to_section("", "X", "y").starts_with("## X"));
    }
}
