//! `tfa card coverage --placement` — Task E2. Interface: skills/training-fast-anything/interfaces.md §6.
//!
//! Checks `ontology/cards/placement/<module>.yaml` against the v1 cards and `vocab.yaml`:
//! - every id of `cards/<module>.md` is placed exactly once in `placement/<module>.yaml`, no extra ids
//! - `part:` / `generator:` / `slot:` / `harness:` names are vocab words, `repair:` is an fta-prof rule id
//! - `part:<p>` ids are in `parts/<p>.yaml` `embeds` (once that part yaml exists; missing yamls are listed as pending)
//! - cross-card consistency: `v2` (LLM-only) must not be applied in v1 by another card, and a
//!   `harness:<tool>` technique is technique-wide (same tool, never `none`, in every card placing it),
//!   and a slot kind's owner card (vocab `slot_kinds[].module`) vetoes: what it places `none` may not
//!   reach that kind's menu through another card.
//!   Other differences (e.g. `slot:integrator` in sim, `none` in policy) are module-local and allowed.
use crate::native_cli::{paths, CardCoverageArgs, Env, MODULES};
use crate::placement_types::{load_placement, Place, Placement, Vocab};
use crate::unit::Outcome;
use crate::util::Res;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const FTA_PROF_ANALYZE: &str = include_str!("../../tools/fta-prof/src/analyze.rs");
const FTA_PROF_TECHNIQUES: &str = include_str!("../../tools/fta-prof/src/techniques.rs");

fn quoted(s: &str) -> Vec<String> {
    let mut v = vec![];
    let mut it = s.split('"');
    it.next();
    while let Some(q) = it.next() {
        v.push(q.to_string());
        it.next();
    }
    v
}

/// fta-prof finding rule ids (`analyze::RULE_IDS` ∪ keys of `techniques::RULES`), read from its source at build time.
pub fn fta_prof_rules() -> BTreeSet<String> {
    let mut r: BTreeSet<String> = FTA_PROF_ANALYZE
        .split("pub const RULE_IDS")
        .nth(1)
        .and_then(|t| t.split("];").next())
        .map(quoted)
        .unwrap_or_default()
        .into_iter()
        .collect();
    r.extend(fta_prof_mapping().into_keys());
    r
}

/// fta-prof `techniques::RULES`: rule id -> technique ids.
pub fn fta_prof_mapping() -> BTreeMap<String, Vec<String>> {
    let body = FTA_PROF_TECHNIQUES.split("pub const RULES").nth(1).and_then(|t| t.split("\n];").next()).unwrap_or("");
    body.lines()
        .filter_map(|l| {
            let q = quoted(l);
            (q.len() >= 2).then(|| (q[0].clone(), q[1..].to_vec()))
        })
        .collect()
}

/// ids listed as `- [ ] <id>` in `ontology/cards/<module>.md`
pub fn card_ids(root: &Path, module: &str) -> Res<Vec<String>> {
    let p = root.join(format!("ontology/cards/{module}.md"));
    let s = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    Ok(s.lines().filter_map(|l| l.strip_prefix("- [ ] ")).filter_map(|l| l.split_whitespace().next()).map(String::from).collect())
}

/// All `placement/<module>.yaml` that exist, by module.
pub fn load_all(dir: &Path) -> Res<BTreeMap<String, Vec<Placement>>> {
    let mut m = BTreeMap::new();
    for md in MODULES {
        let p = dir.join(format!("{md}.yaml"));
        if p.exists() {
            m.insert(md.to_string(), load_placement(&p)?);
        }
    }
    Ok(m)
}

fn embeds(parts_dir: &Path, part: &str) -> Option<BTreeSet<String>> {
    let t = std::fs::read_to_string(parts_dir.join(format!("{part}.yaml"))).ok()?;
    let v: serde_yaml::Value = serde_yaml::from_str(&t).ok()?;
    Some(v["embeds"].as_sequence().map(|s| s.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default())
}

#[derive(Debug, Default, serde::Serialize)]
pub struct Report {
    pub placed: BTreeMap<String, usize>,
    pub unplaced: Vec<String>,
    pub extra: Vec<String>,
    pub duplicate: Vec<String>,
    pub bad_word: Vec<String>,
    pub not_embedded: Vec<String>,
    pub parts_pending: Vec<String>,
    pub conflicts: Vec<String>,
    /// ids placed differently across cards in an allowed (module-local) way
    pub module_local_differences: usize,
}
impl Report {
    pub fn ok(&self) -> bool {
        self.unplaced.is_empty() && self.extra.is_empty() && self.duplicate.is_empty() && self.bad_word.is_empty() && self.not_embedded.is_empty() && self.conflicts.is_empty()
    }
}

/// `root`: holds `ontology/cards/<module>.md`; `vocab`: vocabulary.
pub fn check(root: &Path, vocab: &Vocab, placement_dir: &Path, parts_dir: &Path) -> Res<Report> {
    let rules = fta_prof_rules();
    let all = load_all(placement_dir)?;
    let mut r = Report::default();
    let mut by_id: BTreeMap<String, BTreeMap<String, Place>> = BTreeMap::new();
    let mut pending = BTreeSet::new();
    for md in MODULES {
        let card = card_ids(root, md)?;
        let Some(pl) = all.get(*md) else {
            r.unplaced.extend(card.iter().map(|i| format!("{md}: {i} (no placement/{md}.yaml)")));
            continue;
        };
        let mut seen = BTreeSet::new();
        for p in pl {
            if !seen.insert(p.id.clone()) {
                r.duplicate.push(format!("{md}: {}", p.id));
            }
            let bad = match &p.place {
                Place::Part(n) => !vocab.has_part(n),
                Place::Generator(n) => !vocab.has_generator(n),
                Place::Slot(n) => !vocab.has_slot(n),
                Place::Harness(n) => !vocab.has_harness(n),
                Place::Repair(n) => !rules.contains(n),
                Place::V2 | Place::None => false,
            };
            if bad {
                r.bad_word.push(format!("{md}: {} -> {} (not in vocab.yaml{})", p.id, p.place, if matches!(p.place, Place::Repair(_)) { " / fta-prof rules" } else { "" }));
            }
            if let Place::Part(n) = &p.place {
                match embeds(parts_dir, n) {
                    Some(e) if !e.contains(&p.id) => r.not_embedded.push(format!("{md}: {} -> part:{n} (not in parts/{n}.yaml embeds)", p.id)),
                    None => {
                        pending.insert(n.clone());
                    }
                    _ => {}
                }
            }
            by_id.entry(p.id.clone()).or_default().insert(md.to_string(), p.place.clone());
        }
        let cs: BTreeSet<&String> = card.iter().collect();
        r.unplaced.extend(card.iter().filter(|i| !seen.contains(*i)).map(|i| format!("{md}: {i}")));
        r.extra.extend(seen.iter().filter(|i| !cs.contains(i)).map(|i| format!("{md}: {i} (not in {md}.md)")));
        r.placed.insert(md.to_string(), seen.len());
    }
    r.parts_pending = pending.into_iter().collect();
    // `none` placements that only wait for a part (ontology/cards/parts_backlog.yaml) are no owner veto
    let backlog: BTreeSet<(String, String)> = all
        .iter()
        .flat_map(|(m, pl)| pl.iter().filter(|p| p.place == Place::None && p.note.as_deref().unwrap_or("").starts_with("[backlog:")).map(move |p| (m.clone(), p.id.clone())))
        .collect();
    for (id, d) in &by_id {
        let before = r.conflicts.len();
        let active: Vec<String> = d.iter().filter(|(_, p)| !matches!(p, Place::V2 | Place::None)).map(|(m, p)| format!("{m}={p}")).collect();
        let v2: Vec<&String> = d.iter().filter(|(_, p)| **p == Place::V2).map(|(m, _)| m).collect();
        if !v2.is_empty() && !active.is_empty() {
            r.conflicts.push(format!("{id}: v2 in {v2:?} but applied in v1 by {}", active.join(", ")));
        }
        let tools: BTreeSet<&String> = d.values().filter_map(|p| if let Place::Harness(t) = p { Some(t) } else { None }).collect();
        if tools.len() > 1 {
            r.conflicts.push(format!("{id}: different harness tools {tools:?}"));
        }
        if !tools.is_empty() {
            let none: Vec<&String> = d.iter().filter(|(_, p)| **p == Place::None).map(|(m, _)| m).collect();
            if !none.is_empty() {
                r.conflicts.push(format!("{id}: harness:{} is technique-wide but none in {none:?}", tools.iter().next().unwrap()));
            }
        }
        for (m, p) in d {
            if let Place::Slot(k) = p {
                if let Some(o) = vocab.slot_owner(k) {
                    if o != m && d.get(o) == Some(&Place::None) && !backlog.contains(&(o.to_string(), id.clone())) {
                        r.conflicts.push(format!("{id}: {m} puts it on slot:{k} but the kind's owner card {o} rejects it (none)"));
                    }
                }
            }
        }
        if r.conflicts.len() == before && d.values().collect::<BTreeSet<_>>().len() > 1 {
            r.module_local_differences += 1;
        }
    }
    Ok(r)
}

pub fn run(env: &Env, a: &CardCoverageArgs) -> Res<Outcome> {
    let root = env.plugin_root()?;
    let vocab = Vocab::load(&root.join(paths::VOCAB))?;
    let pd = a.placement_dir.clone().map(|p| env.path(p)).unwrap_or_else(|| root.join(paths::PLACEMENT));
    let parts = a.parts_dir.clone().map(|p| env.path(p)).unwrap_or_else(|| root.join("native/fta-core/parts"));
    let r = check(&root, &vocab, &pd, &parts)?;
    let ok = r.ok();
    let total: usize = r.placed.values().sum();
    let mut t = format!(
        "placement: {} {total} ids placed over {} cards; unplaced {}, extra {}, dup {}, bad word {}, not embedded {}, cross-card conflicts {} ({} allowed module-local differences)\n",
        if ok { "PASS" } else { "FAIL" },
        r.placed.len(),
        r.unplaced.len(),
        r.extra.len(),
        r.duplicate.len(),
        r.bad_word.len(),
        r.not_embedded.len(),
        r.conflicts.len(),
        r.module_local_differences
    );
    if !r.parts_pending.is_empty() {
        t += &format!("parts yaml pending (embeds not checked): {}\n", r.parts_pending.join(" "));
    }
    for l in r.unplaced.iter().chain(&r.extra).chain(&r.duplicate).chain(&r.bad_word).chain(&r.not_embedded).chain(&r.conflicts).take(7) {
        t += &format!("  {l}\n");
    }
    Ok(Outcome::new(if ok { "pass" } else { "fail" }, json!(r), t))
}
