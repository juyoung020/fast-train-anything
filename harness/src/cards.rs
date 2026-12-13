use crate::util::Outcome;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const BUCKETS: &[&str] = &["sim", "obs", "policy", "algo", "runner", "datapath", "verify", "v2", "none"];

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
    Ok(s.lines().filter_map(|l| l.strip_prefix("- [ ] ")).filter_map(|l| l.split_whitespace().next()).map(String::from).collect())
}

pub fn coverage(root: &Path) -> Result<Outcome, String> {
    let tech = technique_ids(root)?;
    let idx = index_ids(root);
    let known: BTreeSet<String> = tech.union(&idx).cloned().collect();
    let p = root.join("ontology/cards/card_map.yaml");
    let raw = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    let map: BTreeMap<String, serde_yaml::Value> = serde_yaml::from_str(&raw).map_err(|e| format!("card_map.yaml: {e}"))?;
    let mut cards = BTreeMap::new();
    for b in BUCKETS {
        cards.insert(*b, card_ids(root, b)?);
    }
    let missing: Vec<&String> = tech.iter().chain(idx.iter()).filter(|i| !map.contains_key(*i)).collect::<BTreeSet<_>>().into_iter().collect();
    let unknown: Vec<&String> = map.keys().filter(|i| !known.contains(*i)).collect();
    let mut absent = vec![];
    let mut bad_bucket = vec![];
    let mut no_reason = vec![];
    let mut counts: BTreeMap<&str, usize> = BUCKETS.iter().map(|b| (*b, 0)).collect();
    let mut multi = 0;
    for (id, v) in &map {
        let mods: Vec<String> = v["modules"].as_sequence().map(|s| s.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
        if mods.is_empty() {
            bad_bucket.push(format!("{id}: no modules"));
        }
        if mods.iter().filter(|m| BUCKETS[..7].contains(&m.as_str())).count() > 1 {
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
    }
    let only_md: Vec<&String> = tech.difference(&idx).collect();
    let only_idx: Vec<&String> = idx.difference(&tech).collect();
    let ok = missing.is_empty() && unknown.is_empty() && absent.is_empty() && bad_bucket.is_empty() && no_reason.is_empty();
    let data = json!({"techniques_md": tech.len(), "index": idx.len(), "card_map": map.len(), "counts": counts, "multi_module": multi,
        "missing": missing, "unknown": unknown, "absent_from_card": absent, "bad_bucket": bad_bucket, "none_without_reason": no_reason,
        "only_in_techniques_md": only_md, "only_in_index": only_idx});
    let mut text = format!("card coverage: {} ids in card_map (TECHNIQUES.md {}, index.json {}), multi-module {multi}\n", map.len(), tech.len(), idx.len());
    for (b, n) in &counts {
        text += &format!("  {b:<9}{n}\n");
    }
    if !only_md.is_empty() || !only_idx.is_empty() {
        text += &format!("  note: only in TECHNIQUES.md {only_md:?}, only in index.json {only_idx:?}\n");
    }
    if ok {
        text += "PASS every id is in card_map and in each card it lists";
        Ok(Outcome::new("pass", data, text))
    } else {
        text += &format!("FAIL missing {missing:?} unknown {unknown:?} absent {absent:?} bad {bad_bucket:?} none-without-reason {no_reason:?}\n  fix: tfa card build");
        Ok(Outcome::new("fail", data, text))
    }
}

fn placements(root: &Path, module: &str) -> BTreeMap<String, String> {
    let p = root.join(format!("ontology/cards/placement/{module}.yaml"));
    let Some(v) = std::fs::read_to_string(p).ok().and_then(|t| serde_yaml::from_str::<serde_yaml::Value>(&t).ok()) else { return BTreeMap::new() };
    v.as_sequence()
        .map(|s| s.iter().filter_map(|e| Some((e.get("id")?.as_str()?.to_string(), e.get("place")?.as_str()?.to_string()))).collect())
        .unwrap_or_default()
}

fn part_embeds(root: &Path) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let Ok(rd) = std::fs::read_dir(root.join("native/fta-core/parts")) else { return out };
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().is_none_or(|x| x != "yaml") {
            continue;
        }
        if let Some(v) = std::fs::read_to_string(&p).ok().and_then(|t| serde_yaml::from_str::<serde_yaml::Value>(&t).ok()) {
            for x in v.get("embeds").and_then(|x| x.as_sequence()).map(|s| s.as_slice()).unwrap_or(&[]) {
                if let Some(id) = x.as_str() {
                    out.insert(id.to_string());
                }
            }
        }
    }
    out
}

fn skip_reason(place: Option<&str>, embedded: bool) -> Option<&'static str> {
    if embedded {
        return Some("built-in");
    }
    match place.map(|p| p.split(':').next().unwrap_or(p)) {
        Some("none") | Some("v2") => Some("rejected"),
        Some("part") | Some("generator") | Some("harness") => Some("built-in"),
        _ => None,
    }
}

fn applicable_view(root: &Path, name: &str, text: &str) -> (String, usize, usize, usize) {
    let place = placements(root, name);
    let emb = part_embeds(root);
    let (mut rej, mut built) = (0, 0);
    let mut kept: Vec<String> = vec![];
    let mut group: Option<String> = None;
    let mut group_items: Vec<String> = vec![];
    let flush = |kept: &mut Vec<String>, group: &Option<String>, items: &mut Vec<String>| {
        if let Some(g) = group {
            if !items.is_empty() {
                let title = g.rsplit_once(" (").map(|x| x.0).unwrap_or(g);
                kept.push(format!("{title} ({})", items.len()));
                kept.push(String::new());
                kept.append(items);
                kept.push(String::new());
            }
        }
        items.clear();
    };
    for l in text.lines() {
        if l.starts_with("## ") {
            flush(&mut kept, &group, &mut group_items);
            group = Some(l.to_string());
        } else if let Some(rest) = l.strip_prefix("- [ ] ") {
            let id = rest.split_whitespace().next().unwrap_or("");
            match skip_reason(place.get(id).map(|s| s.as_str()), emb.contains(id)) {
                Some("rejected") => rej += 1,
                Some(_) => built += 1,
                None => {
                    let p = place.get(id).map(|p| format!(" [{p}]")).unwrap_or_default();
                    group_items.push(format!("{l}{p}"));
                }
            }
        }
    }
    flush(&mut kept, &group, &mut group_items);
    let n = kept.iter().filter(|l| l.starts_with("- [ ] ")).count();
    let head = format!(
        "# card: {name} — {n} techniques to consider ({built} already built into fta-core parts/generator/harness, {rej} rejected none/v2 hidden; `tfa card {name} --all` for all)\n\n"
    );
    (head + &kept.join("\n"), n, built, rej)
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
    if !BUCKETS.contains(&name) {
        return Err(format!("unknown card `{name}` (one of {}, coverage or build)", BUCKETS.join(", ")));
    }
    let p = root.join(format!("ontology/cards/{name}.md"));
    let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    let ids: Vec<String> = card_ids(root, name)?.into_iter().collect();
    if all || name == "v2" || name == "none" {
        return Ok(Outcome::info(json!({"card": name, "path": p, "count": ids.len(), "all": true, "text": text}), text));
    }
    let (view, n, built, rej) = applicable_view(root, name, &text);
    Ok(Outcome::info(json!({"card": name, "path": p, "count": ids.len(), "shown": n, "built_in": built, "rejected": rej, "text": view}), view))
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
        let full = card_opts(root, "sim", true).unwrap();
        let short = card_opts(root, "sim", false).unwrap();
        assert!(short.data["shown"].as_u64().unwrap() < full.data["count"].as_u64().unwrap());
    }
    #[test]
    fn skip_rules() {
        assert_eq!(skip_reason(Some("none"), false), Some("rejected"));
        assert_eq!(skip_reason(Some("v2"), false), Some("rejected"));
        assert_eq!(skip_reason(Some("part:tile"), false), Some("built-in"));
        assert_eq!(skip_reason(Some("slot:mlp"), true), Some("built-in"));
        assert_eq!(skip_reason(Some("slot:mlp"), false), None);
        assert_eq!(skip_reason(Some("repair:dram-bound"), false), None);
        assert_eq!(skip_reason(None, false), None);
    }
}
