use crate::native_cli::{paths, Env};
use crate::util::Outcome;
use crate::util::Res;
use serde::Serialize;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Term {
    pub term: String,
    pub def: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Problem {
    pub file: String,
    pub term: String,
    pub msg: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChangeRequest {
    pub id: String,
    pub status: String,
    pub text: String,
}

pub const STANDARD_TERMS: &str = "ontology/standard_terms.txt";
pub const SLICE_MAX: usize = 2000;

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
    let mut out = vec![];
    for l in lines {
        let t0 = l.trim().trim_start_matches(['-', ' ']);
        let Some(rest) = t0.strip_prefix("**") else { continue };
        let Some(end) = rest.find("**") else { continue };
        let term = rest[..end].trim().to_string();
        let mut after = rest[end + 2..].trim_start();
        if after.starts_with("{#") {
            after = after.find('}').map(|i| after[i + 1..].trim_start()).unwrap_or(after);
        }
        if let (false, Some(def)) = (term.is_empty(), after.strip_prefix(':')) {
            out.push(Term { term, def: def.trim().to_string() });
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

pub fn fields(def: &str) -> Vec<String> {
    def.split('`').skip(1).step_by(2).map(str::trim)
        .filter(|f| f.contains('_') && f.chars().next().is_some_and(|c| c.is_ascii_lowercase()) && f.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.') && !f.ends_with(".json") && !f.ends_with(".yaml"))
        .map(String::from).collect()
}

fn singular(w: &str) -> &str {
    w.strip_suffix("es").filter(|_| w.ends_with("ses") || w.ends_with("xes")).or_else(|| w.strip_suffix('s').filter(|_| !w.ends_with("ss"))).unwrap_or(w)
}

pub fn standard_has(std: &[String], term: &str) -> bool {
    let t = term.to_lowercase();
    std.iter().any(|s| *s == t || singular(s) == singular(&t))
}

pub fn code_has(code: &str, term: &str) -> bool {
    let t = term.to_lowercase();
    [t.clone(), t.replace(' ', "_"), t.replace(' ', "-"), t.replace(' ', "")].iter().any(|v| code.contains(v.as_str()))
}

fn read_tree(dir: &Path, exts: &[&str], out: &mut String) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if !["target", ".git", "wt", "targets", "node_modules"].contains(&e.file_name().to_string_lossy().as_ref()) {
                read_tree(&p, exts, out);
            }
        } else if p.extension().is_some_and(|x| exts.contains(&x.to_string_lossy().as_ref())) {
            out.push_str(&std::fs::read_to_string(&p).unwrap_or_default().to_lowercase());
            out.push('\n');
        }
    }
}

pub fn code_corpus(root: &Path, project: &Path) -> String {
    let mut s = String::new();
    for d in [root.join("harness/src"), root.join("tools"), root.join("native"), project.join("native")] {
        read_tree(&d, &["rs", "cu", "cuh", "py", "h", "cpp"], &mut s);
    }
    read_tree(&project.join(".tfa"), &["json", "yaml"], &mut s);
    s.push_str(&std::fs::read_to_string(project.join(crate::native_cli::paths::CONTRACT)).unwrap_or_default().to_lowercase());
    s
}

pub fn load_standard(root: &Path) -> Vec<String> {
    std::fs::read_to_string(root.join(STANDARD_TERMS)).unwrap_or_default().lines().map(|l| l.trim().to_lowercase()).filter(|l| !l.is_empty() && !l.starts_with('#')).collect()
}

fn abbrev(w: &str) -> bool {
    w.chars().any(|c| c.is_ascii_digit()) || w.chars().filter(|c| c.is_uppercase()).count() >= 2
}

pub fn check_terms(terms: &[(String, Term)], code: &str, std: &[String]) -> Vec<Problem> {
    let mut out = vec![];
    for (i, (f, a)) in terms.iter().enumerate() {
        let fs = fields(&a.def);
        if !code_has(code, &a.term) && !standard_has(std, &a.term) && !fs.iter().any(|x| code.contains(&x.to_lowercase())) {
            out.push(Problem { file: f.clone(), term: a.term.clone(), msg: format!("**{}** is neither a name in code or tool output nor in {STANDARD_TERMS}: give it its standard name", a.term) });
        }
        for x in fs.iter().filter(|x| !code.contains(&x.to_lowercase())) {
            out.push(Problem { file: f.clone(), term: a.term.clone(), msg: format!("**{}**: field `{x}` no longer exists in code: rename the entry with the field", a.term) });
        }
        for (g, b) in &terms[i + 1..] {
            let (wa, wb) = (a.term.split_whitespace().next().unwrap_or(""), b.term.split_whitespace().next().unwrap_or(""));
            if a.term.eq_ignore_ascii_case(&b.term) {
                out.push(Problem { file: g.clone(), term: b.term.clone(), msg: format!("**{}** is defined twice ({f}, {g}): one word, one meaning", b.term) });
            } else if wa.eq_ignore_ascii_case(wb) && abbrev(wa) {
                out.push(Problem { file: g.clone(), term: b.term.clone(), msg: format!("`{wa}` names two things: **{}** ({f}) and **{}** ({g}): give one its standard name", a.term, b.term) });
            }
        }
    }
    out
}

pub fn glossary_slice_in(root: Option<&Path>, project: Option<&Path>, role: &str, module: &str) -> String {
    let mut proj = project.map(project_glossary).unwrap_or_default();
    let m = module.to_lowercase();
    proj.sort_by_key(|t| !(m.is_empty() || t.def.to_lowercase().contains(&m) || t.term.to_lowercase().contains(&m)));
    let brief = root.and_then(|r| std::fs::read_to_string(r.join(format!("skills/training-fast-anything/agents/{role}.md"))).ok()).unwrap_or_default().to_lowercase();
    let mut general = root.map(fta_glossary).unwrap_or_default();
    general.sort_by_key(|t| !brief.contains(&t.term.to_lowercase()));
    let mut out = String::from("Glossary (use these words in these senses):\n");
    let mut seen: Vec<String> = vec![];
    for t in proj.iter().chain(&general) {
        let l = format!("- {}: {}\n", t.term, crate::util::clip(&t.def, 160));
        if seen.contains(&t.term.to_lowercase()) || out.len() + l.len() > SLICE_MAX {
            continue;
        }
        seen.push(t.term.to_lowercase());
        out.push_str(&l);
    }
    out
}

pub fn guess_root() -> Option<PathBuf> {
    let ok = |d: &Path| d.join("skills/training-fast-anything/GLOSSARY.md").exists();
    if let Some(r) = std::env::var_os("CLAUDE_PLUGIN_ROOT").map(PathBuf::from).filter(|r| ok(r)) {
        return Some(r);
    }
    std::env::current_exe().ok()?.ancestors().find(|d| ok(d)).map(Path::to_path_buf)
}

pub fn glossary_slice(role: &str, module: &str) -> String {
    let project = std::env::current_dir().ok().and_then(|d| crate::hook::project_of(&d));
    glossary_slice_in(guess_root().as_deref(), project.as_deref(), role, module)
}

pub fn recurring(projects: &[PathBuf]) -> Vec<(String, usize)> {
    let mut m: BTreeMap<String, (String, std::collections::BTreeSet<usize>)> = BTreeMap::new();
    for (i, p) in projects.iter().enumerate() {
        for t in project_glossary(p) {
            m.entry(t.term.to_lowercase()).or_insert((t.term.clone(), Default::default())).1.insert(i);
        }
    }
    m.into_values().filter(|(_, s)| s.len() >= 2).map(|(t, s)| (t, s.len())).collect()
}

pub fn run_learn(env: &Env, projects: &[PathBuf]) -> Res<Outcome> {
    let root = env.plugin_root()?;
    let mut ps: Vec<PathBuf> = projects.iter().map(|p| env.path(p)).collect();
    if ps.is_empty() {
        ps.push(env.project.clone());
        if let Ok(rd) = std::fs::read_dir(root.join(paths::EVAL_PROJECTS)) {
            ps.extend(rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()));
        }
    }
    let fta = fta_glossary(&root);
    let r: Vec<(String, usize)> = recurring(&ps).into_iter().filter(|(t, _)| !fta.iter().any(|f| f.term.eq_ignore_ascii_case(t))).collect();
    let mut text = format!("{} project glossary term(s) recur in 2+ of {} projects and are not in GLOSSARY.md", r.len(), ps.len());
    for (t, n) in &r {
        text.push_str(&format!("\n  {t} ({n} projects)"));
    }
    Ok(Outcome::info(json!({"recurring": r.iter().map(|(t, n)| json!({"term": t, "projects": n})).collect::<Vec<_>>(), "projects": ps.len()}), text))
}

const SEED: &str = include_str!("standard_seed.txt");
const STOP: &[&str] = &["the", "a", "an", "of", "in", "on", "to", "and", "or", "for", "by", "we", "it", "this", "that", "with", "as", "at", "is", "our", "figure", "table", "section", "fig", "if", "when", "then", "but", "so", "all", "each", "one", "two", "these", "they", "here", "now", "you", "i", "let", "what", "how", "why"];

pub fn extract_terms(text: &str) -> BTreeMap<String, usize> {
    let mut m = BTreeMap::new();
    let words: Vec<&str> = text.split(|c: char| !(c.is_alphanumeric() || c == '-' || c == '_' || c == '.')).map(|w| w.trim_matches('.')).filter(|w| !w.is_empty()).collect();
    let cap = |w: &str| w.chars().next().is_some_and(|c| c.is_uppercase()) && w.len() >= 2 && !STOP.contains(&w.to_lowercase().as_str());
    let mut i = 0;
    while i < words.len() {
        if cap(words[i]) {
            let mut j = i;
            while j < words.len() && j - i < 3 && cap(words[j]) {
                j += 1;
            }
            if j - i >= 2 || abbrev(words[i]) {
                *m.entry(words[i..j].join(" ").to_lowercase()).or_insert(0) += 1;
            }
            i = j;
        } else {
            if words[i].contains("__") && words[i].starts_with(|c: char| c.is_ascii_lowercase()) && words[i].chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '.') {
                *m.entry(words[i].to_string()).or_insert(0) += 3;
            }
            i += 1;
        }
    }
    m
}

pub fn run_terms_build(env: &Env, research: Option<&Path>) -> Res<Outcome> {
    let root = env.plugin_root()?;
    let research = research.map(Path::to_path_buf).unwrap_or_else(|| root.parent().unwrap_or(&root).join("fta-research"));
    let mut text = String::new();
    let mut raw = String::new();
    for (d, exts) in [(research.join("papers"), &["txt"][..]), (research.join("gpu-philosophy"), &["md", "txt"][..]), (research.join("videos/cuda-30min-zachary-huang"), &["txt"][..])] {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            if e.path().extension().is_some_and(|x| exts.contains(&x.to_string_lossy().as_ref())) {
                raw.push_str(&std::fs::read_to_string(e.path()).unwrap_or_default());
                raw.push('\n');
            }
        }
    }
    let mut tools = String::new();
    for d in std::fs::read_dir(root.join("tools")).into_iter().flatten().flatten() {
        let mut s = String::new();
        let src = d.path().join("src");
        if src.is_dir() {
            for f in std::fs::read_dir(&src).into_iter().flatten().flatten() {
                s.push_str(&std::fs::read_to_string(f.path()).unwrap_or_default());
            }
        }
        tools.push_str(&s);
    }
    let mut set: std::collections::BTreeSet<String> = SEED.lines().map(|l| l.trim().to_lowercase()).filter(|l| !l.is_empty()).collect();
    for (t, n) in extract_terms(&raw) {
        if n >= 3 {
            set.insert(t);
        }
    }
    for (t, _) in extract_terms(&tools).into_iter().filter(|(t, _)| t.contains("__")) {
        set.insert(t);
    }
    text.push_str("# standard terms: generated by `tfa glossary terms-build` (FTA owner, at release) from the CUDA guides, Nsight Compute names in tools/ and the saved papers; one term per line\n");
    for t in &set {
        text.push_str(t);
        text.push('\n');
    }
    let out = root.join(STANDARD_TERMS);
    std::fs::write(&out, &text).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(Outcome::info(json!({"terms": set.len(), "file": out.display().to_string(), "research": research.display().to_string()}), format!("wrote {} standard terms to {}", set.len(), out.display())))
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

pub const SPEC_SKELETON: &str = "# SPEC

The design record of this project: what the native program computes and why it is built this way. Code carries no comments: every reason lives here, and every
normative claim is a bullet `- [claim S-<n>] ... (spec/steps/NN_name.py)` that names the step reproducing it.
State only what is true now: replace or delete text that stopped being true (git keeps history).
`tfa spec check` runs every step. A change to behaviour or design updates this file and its steps first; the
contract (native/contract.yaml) and the code are then regenerated to match.

## Glossary

## Blocking unknowns

## Design

- [claim S-001] the contract passes `tfa contract check` (spec/steps/00_contract_check.py)

## Kernel slots

## Change requests

## Measurements

## Rounds

One entry per repair round, oldest first: the repair writes what it changed and what it tried and dropped, each speed claim as a claim with a step that re-times it; the harness adds the measured result line.
";

pub fn project_problems(project: &Path, root: Option<&Path>) -> Vec<Problem> {
    let fta = root.map(fta_glossary).unwrap_or_default();
    let fta_repo = root.is_some_and(|r| std::path::absolute(r).ok() == std::path::absolute(project).ok());
    let terms: Vec<(String, Term)> = fta.into_iter().map(|t| ("GLOSSARY.md".to_string(), t)).chain(project_glossary(project).into_iter().map(|t| ("SPEC.md".to_string(), t))).collect();
    let code = root.map(|r| code_corpus(r, project)).unwrap_or_else(|| code_corpus(project, project));
    let std = root.map(load_standard).unwrap_or_default();
    check_terms(&terms, &code, &std).into_iter().filter(|p| fta_repo || p.file == "SPEC.md").collect()
}

pub fn run_check(env: &Env) -> Res<Outcome> {
    let root = env.plugin_root()?;
    let fta = fta_glossary(&root);
    let proj = project_glossary(&env.project);
    let (n_fta, n_proj) = (fta.len(), proj.len());
    let terms: Vec<(String, Term)> = fta.into_iter().map(|t| ("GLOSSARY.md".to_string(), t)).chain(proj.into_iter().map(|t| ("SPEC.md".to_string(), t))).collect();
    let problems = check_terms(&terms, &code_corpus(&root, &env.project), &load_standard(&root));
    let data = json!({"problems": problems, "fta_terms": n_fta, "project_terms": n_proj});
    if problems.is_empty() {
        return Ok(Outcome::new("pass", data, format!("PASS glossary  {n_fta} FTA terms, {n_proj} project terms")));
    }
    let mut lines = vec![format!("FAIL glossary  {} problem(s)", problems.len())];
    lines.extend(problems.iter().map(|p| format!("  {}: {}", p.file, p.msg)));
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
    fn one_line_terms_and_requests() {
        let md = "## Glossary\n\n**Env step** {#env-step}: one physics tick (`env_per_step`).\ncontinuation ignored\n**Decision**: one policy query.\n\n## Design\nx";
        let t = parse_terms(&section(md, Some("Glossary")));
        assert_eq!(t, vec![Term { term: "Env step".into(), def: "one physics tick (`env_per_step`).".into() }, Term { term: "Decision".into(), def: "one policy query.".into() }]);
        assert_eq!(fields(&t[0].def), vec!["env_per_step"]);
        assert_eq!(fields("blocks (`sol.json`), `native/`, `raw`"), Vec::<String>::new());
        let s = append_to_section("# S\n\n## Change requests\n\n- CR-1 [folded] a\n\n## M\n", "Change requests", "- CR-2 [open] b");
        let r = change_requests(&s);
        assert_eq!((r.len(), r[1].status.as_str()), (2, "open"));
        assert!(s.contains("- CR-2 [open] b\n\n## M"));
        assert!(append_to_section("", "X", "y").starts_with("## X"));
    }

    #[test]
    fn two_doors_one_meaning_live_fields() {
        let t = |s: &str| parse_terms(&[s])[0].clone();
        let terms: Vec<(String, Term)> = [
            ("G", "**Warp**: 32 threads (`warp_exec_pct`)."),
            ("G", "**Bank conflicts**: serialized shared accesses."),
            ("G", "**Lane**: one env in the batch."),
            ("G", "**Gizmo**: a coined word."),
            ("G", "**Spill**: registers in local memory (`spill_bytes`)."),
            ("G", "**L1 test**: per-kernel check."),
            ("S", "**L1 cache**: per-SM cache."),
            ("S", "**lane**: dup."),
        ].iter().map(|(f, s)| (f.to_string(), t(s))).collect();
        let code = "let warp_exec_pct = 1; let lane = 0; l1 test l1 cache";
        let std = vec!["bank conflict".to_string(), "spill".to_string()];
        let p = check_terms(&terms, code, &std);
        let msgs: Vec<String> = p.iter().map(|p| format!("{}|{}", p.term, &p.msg[..p.msg.len().min(30)])).collect();
        assert_eq!(p.len(), 4, "{msgs:?}");
        assert!(p.iter().any(|p| p.term == "Gizmo" && p.msg.contains("neither")));
        assert!(p.iter().any(|p| p.term == "Spill" && p.msg.contains("`spill_bytes` no longer exists")));
        assert!(p.iter().any(|p| p.msg.contains("`L1` names two things")));
        assert!(p.iter().any(|p| p.msg.contains("defined twice")));
    }

    #[test]
    fn slice_is_small_and_learn_lists_recurring() {
        let d = std::env::temp_dir().join(format!("tfa_gloss_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let mut g = String::from("# S\n\n## Glossary\n\n");
        for i in 0..80 {
            g.push_str(&format!("**Term{i}**: meaning number {i} of the sim module, long enough to fill the slice.\n"));
        }
        for p in ["a", "b", "c"] {
            std::fs::create_dir_all(d.join(p)).unwrap();
        }
        std::fs::write(d.join("a/SPEC.md"), &g).unwrap();
        std::fs::write(d.join("b/SPEC.md"), "## Glossary\n\n**term3**: x.\n**Solo**: y.\n").unwrap();
        let s = glossary_slice_in(None, Some(&d.join("a")), "worker", "sim");
        assert!(s.len() <= SLICE_MAX && s.contains("- Term0: meaning number 0"));
        assert_eq!(recurring(&[d.join("a"), d.join("b"), d.join("c")]), vec![("Term3".to_string(), 2)]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn extracts_title_case_phrases_and_metrics() {
        let m = extract_terms("The Shared Memory bank. and Shared Memory. l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum and SM count");
        assert_eq!(m.get("shared memory"), Some(&2));
        assert!(m.contains_key("l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum"));
        assert!(m.contains_key("sm"));
    }
}
