use crate::cardbuild::{validate_briefs, REF_MARK};
use crate::native_cli::MODULES;
use crate::util::Outcome;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const OTHER_BUCKETS: &[&str] = &["v2", "none"];

pub fn buckets() -> impl Iterator<Item = &'static str> {
    MODULES.iter().chain(OTHER_BUCKETS).copied()
}

fn technique_ids(root: &Path) -> Result<BTreeSet<String>, String> {
    let s = std::fs::read_to_string(root.join("ontology/TECHNIQUES.md")).map_err(|e| format!("TECHNIQUES.md: {e}"))?;
    Ok(s.lines()
        .filter_map(|l| l.strip_prefix("| "))
        .filter_map(|l| l.split(" |").next())
        .map(|id| id.trim().to_string())
        .filter(|id| id != "id" && !id.is_empty() && !id.starts_with("---") && id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'))
        .collect())
}

fn index_ids(root: &Path) -> BTreeSet<String> {
    std::fs::read_to_string(root.join("ontology/index.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v["techniques"].as_object().map(|o| o.keys().cloned().collect()))
        .unwrap_or_default()
}

fn card_ids(root: &Path, b: &str) -> Result<BTreeSet<String>, String> {
    let s = std::fs::read_to_string(root.join(format!("ontology/cards/{b}.md"))).map_err(|e| format!("cards/{b}.md: {e}"))?;
    Ok(s.lines().filter_map(crate::cardbuild::card_line_id).map(String::from).collect())
}

pub fn coverage(root: &Path) -> Result<Outcome, String> {
    let tech = technique_ids(root)?;
    let idx = index_ids(root);
    let known: BTreeSet<String> = tech.union(&idx).cloned().collect();
    let p = root.join("ontology/cards/card_map.yaml");
    let raw = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    let map: BTreeMap<String, serde_yaml::Value> = serde_yaml::from_str(&raw).map_err(|e| format!("card_map.yaml: {e}"))?;
    let mut cards = BTreeMap::new();
    for b in buckets() {
        cards.insert(b, card_ids(root, b)?);
    }
    let missing: Vec<&String> = tech.iter().chain(idx.iter()).filter(|i| !map.contains_key(*i)).collect::<BTreeSet<_>>().into_iter().collect();
    let unknown: Vec<&String> = map.keys().filter(|i| !known.contains(*i)).collect();
    let mut absent = vec![];
    let mut bad_bucket = vec![];
    let mut no_reason = vec![];
    let mut counts: BTreeMap<&str, usize> = buckets().map(|b| (b, 0)).collect();
    let mut multi = 0;
    let mut mod_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (id, v) in &map {
        let mods: Vec<String> = v["modules"].as_sequence().map(|s| s.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
        if mods.is_empty() {
            bad_bucket.push(format!("{id}: no modules"));
        }
        if mods.iter().filter(|m| MODULES.contains(&m.as_str())).count() > 1 {
            multi += 1;
        }
        for m in &mods {
            match cards.get(m.as_str()) {
                None => bad_bucket.push(format!("{id}: unknown bucket {m}")),
                Some(c) => {
                    *counts.get_mut(m.as_str()).unwrap() += 1;
                    if !c.contains(id) {
                        absent.push(format!("{id} not in {m}.md"));
                    }
                }
            }
        }
        let reason = v["reason_if_v2_or_none"].as_str().unwrap_or("");
        if mods.iter().any(|m| m == "none") && reason.trim().is_empty() {
            no_reason.push(id.clone());
        }
        mod_map.insert(id.clone(), mods);
    }
    let mut seen: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (b, ids) in &cards {
        for i in ids {
            seen.entry(i.as_str()).or_default().push(b);
        }
    }
    let multi_card: Vec<String> = seen.iter().filter(|(_, v)| v.len() > 1).map(|(i, v)| format!("{i} in {}", v.join(","))).collect();
    let unlisted: Vec<&String> = known.iter().filter(|i| !seen.contains_key(i.as_str())).collect();
    let brief_errors = validate_briefs(root, &known, &mod_map)?;
    let only_md: Vec<&String> = tech.difference(&idx).collect();
    let only_idx: Vec<&String> = idx.difference(&tech).collect();
    let ok = missing.is_empty() && unknown.is_empty() && absent.is_empty() && bad_bucket.is_empty() && no_reason.is_empty() && brief_errors.is_empty() && multi_card.is_empty() && unlisted.is_empty();
    let data = json!({"techniques_md": tech.len(), "index": idx.len(), "card_map": map.len(), "counts": counts, "multi_module": multi,
        "missing": missing, "unknown": unknown, "absent_from_card": absent, "bad_bucket": bad_bucket, "none_without_reason": no_reason, "multi_card": multi_card, "unlisted": unlisted,
        "brief_errors": brief_errors, "only_in_techniques_md": only_md, "only_in_index": only_idx});
    let mut text = format!("card coverage: {} ids in card_map (TECHNIQUES.md {}, index.json {}), multi-module {multi}\n", map.len(), tech.len(), idx.len());
    for (b, n) in &counts {
        text += &format!("  {b:<9}{n}\n");
    }
    if !only_md.is_empty() || !only_idx.is_empty() {
        text += &format!("  note: only in TECHNIQUES.md {only_md:?}, only in index.json {only_idx:?}\n");
    }
    if ok {
        text += "PASS every id is listed on exactly one card (or none with a reason)";
        Ok(Outcome::new("pass", data, text))
    } else {
        text += &format!("FAIL missing {missing:?} unknown {unknown:?} absent {absent:?} bad {bad_bucket:?} none-without-reason {no_reason:?} multi-card {multi_card:?} unlisted {unlisted:?} briefs {brief_errors:?}\n  fix: tfa card build");
        Ok(Outcome::new("fail", data, text))
    }
}

fn brief_view(text: &str) -> (&str, usize) {
    let view = text.split_once(REF_MARK).map(|(head, _)| head).unwrap_or(text).trim_end();
    let shown = view.lines().filter(|l| l.starts_with("- `")).count();
    (view, shown)
}

pub fn card(root: &Path, name: &str) -> Result<Outcome, String> {
    card_opts(root, name, false)
}

pub fn card_opts(root: &Path, name: &str, all: bool) -> Result<Outcome, String> {
    if name == "coverage" {
        return coverage(root);
    }
    if name == "build" {
        return crate::cardbuild::build(root);
    }
    if name == "rebuild" {
        return crate::cardbuild::build_opts(root, true);
    }
    if !buckets().any(|b| b == name) {
        return Err(format!("unknown card `{name}` (one of {}, coverage or build)", buckets().collect::<Vec<_>>().join(", ")));
    }
    let p = root.join(format!("ontology/cards/{name}.md"));
    let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    let count = card_ids(root, name)?.len();
    if all || !MODULES.contains(&name) {
        let lines = text.lines().count();
        return Ok(Outcome::info(json!({"card": name, "path": p, "count": count, "lines": lines, "all": true, "text": text}), text));
    }
    let (view, shown) = brief_view(&text);
    let lines = view.lines().count();
    Ok(Outcome::info(json!({"card": name, "path": p, "count": count, "shown": shown, "lines": lines, "text": view}), view.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repo_cards_cover_everything() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        if !root.join("ontology/cards/card_map.yaml").exists() {
            return;
        }
        let o = coverage(root).unwrap();
        assert_eq!(o.verdict, "pass", "{}", o.text);
        assert_eq!(o.data["multi_module"].as_u64(), Some(0), "{}", o.text);
        let tech = technique_ids(root).unwrap();
        let idx = index_ids(root);
        let missing: Vec<&String> = tech.iter().filter(|i| !idx.contains(*i)).collect();
        assert!(missing.is_empty(), "TECHNIQUES.md ids missing from index.json: {missing:?}");
        let mut owner: BTreeMap<String, usize> = BTreeMap::new();
        for b in buckets() {
            for i in card_ids(root, b).unwrap() {
                *owner.entry(i).or_default() += 1;
            }
        }
        for i in &tech {
            assert_eq!(owner.get(i).copied(), Some(1), "{i} must be listed on exactly one card");
        }
        for m in MODULES {
            let full = card_opts(root, m, true).unwrap();
            let short = card_opts(root, m, false).unwrap();
            let lines = short.data["lines"].as_u64().unwrap();
            assert!(lines <= 80, "{m}: default card has {lines} lines");
            assert!(short.data["shown"].as_u64().unwrap() < full.data["count"].as_u64().unwrap(), "{m}");
            assert!(short.text.contains("## Design decisions"), "{m}");
            assert!(short.text.contains("## Built in"), "{m}");
            assert!(short.text.contains("tfa onto search"), "{m}");
        }
    }
}
