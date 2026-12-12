//! `tfa onto place`: keep `ontology/cards/placement/*.yaml` honest against what is actually built.
//!
//! * `part:<p>` whose id is not in `native/fta-core/parts/<p>.yaml` `embeds`: re-pointed to the part
//!   that does embed it; else moved to the part's fallback slot kind (vocab `parts[].slot`, the worker
//!   implements it there); else (host-side parts) `none`. Every such move is recorded in
//!   `ontology/cards/parts_backlog.yaml` so a part that later embeds it can take it back.
//! * owner veto: a technique placed on `slot:<kind>` by a card that does not own the kind, while the
//!   owning card (vocab `slot_kinds[].module`) places it `none`, becomes `none` there as well.
//! * ids a card no longer lists (`tfa card build` moved them) are dropped from that card's placement;
//!   ids a card lists without a placement are returned as `unplaced` (the update packet asks for them).
//!
//! Deterministic; `write=false` only reports.
use crate::native_cli::MODULES;
use crate::placement_types::{load_placement, Place, Placement, Vocab};
use crate::util::Res;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const BACKLOG_REL: &str = "ontology/cards/parts_backlog.yaml";

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct BacklogItem {
    pub part: String,
    pub id: String,
    pub module: String,
    /// where it is placed meanwhile
    pub now: String,
}

#[derive(Debug, Default, Serialize)]
pub struct PlaceReport {
    pub repointed: Vec<String>,
    /// to the part's slot kind, or to the technique-wide harness tool
    pub to_slot: Vec<String>,
    pub to_none: Vec<String>,
    pub vetoed: Vec<String>,
    pub dropped_extra: Vec<String>,
    pub unplaced: Vec<String>,
    pub files_written: Vec<String>,
}
impl PlaceReport {
    pub fn changes(&self) -> usize {
        self.repointed.len() + self.to_slot.len() + self.to_none.len() + self.vetoed.len() + self.dropped_extra.len()
    }
}

pub fn all_embeds(parts_dir: &Path) -> BTreeMap<String, BTreeSet<String>> {
    let mut m = BTreeMap::new();
    if let Ok(rd) = std::fs::read_dir(parts_dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().map(|x| x == "yaml").unwrap_or(false) {
                if let Some(v) = std::fs::read_to_string(&p).ok().and_then(|t| serde_yaml::from_str::<serde_yaml::Value>(&t).ok()) {
                    let em: BTreeSet<String> = v["embeds"].as_sequence().map(|s| s.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
                    m.insert(p.file_stem().unwrap().to_string_lossy().to_string(), em);
                }
            }
        }
    }
    m
}

/// Leading `#` comment lines of a placement file (kept when it is rewritten).
fn header(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_default().lines().take_while(|l| l.starts_with('#')).map(|l| format!("{l}\n")).collect()
}

pub fn save_with_header(p: &Path, v: &[Placement]) -> Res {
    let h = header(p);
    let body = serde_yaml::to_string(v).map_err(|e| e.to_string())?;
    std::fs::write(p, h + &body).map_err(|e| format!("{}: {e}", p.display()))
}

fn prefix_note(n: &Option<String>, pre: &str) -> Option<String> {
    Some(match n.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) if s.starts_with(pre) => s.to_string(),
        Some(s) => format!("{pre} {s}"),
        None => pre.to_string(),
    })
}

/// `card_ids(module)` -> ids the card lists (None: do not touch unplaced/extra).
pub fn reconcile(root: &Path, vocab: &Vocab, placement_dir: &Path, parts_dir: &Path, write: bool) -> Res<PlaceReport> {
    let emb = all_embeds(parts_dir);
    let mut all: BTreeMap<String, Vec<Placement>> = BTreeMap::new();
    for md in MODULES {
        let p = placement_dir.join(format!("{md}.yaml"));
        if p.exists() {
            all.insert(md.to_string(), load_placement(&p)?);
        }
    }
    let before = all.clone();
    let mut r = PlaceReport::default();
    let mut backlog: BTreeSet<BacklogItem> = std::fs::read_to_string(root.join(BACKLOG_REL)).ok().and_then(|t| serde_yaml::from_str::<Vec<BacklogItem>>(&t).ok()).unwrap_or_default().into_iter().collect();
    // technique-wide harness tool of an id, if any card applies it through our tooling
    let harness: BTreeMap<String, String> = before
        .values()
        .flat_map(|pl| pl.iter().filter_map(|p| if let Place::Harness(t) = &p.place { Some((p.id.clone(), t.clone())) } else { None }))
        .collect();
    // 1. parts that do not embed what is placed on them
    for (md, pl) in all.iter_mut() {
        for p in pl.iter_mut() {
            let Place::Part(n) = &p.place else { continue };
            let n = n.clone();
            let Some(e) = emb.get(&n) else { continue }; // part yaml missing: coverage lists it as pending
            if e.contains(&p.id) {
                continue;
            }
            if let Some((other, _)) = emb.iter().find(|(_, e)| e.contains(&p.id)) {
                r.repointed.push(format!("{md}: {} part:{n} -> part:{other}", p.id));
                p.place = Place::Part(other.clone());
                continue;
            }
            let now = match vocab.part_slot(&n) {
                _ if harness.contains_key(&p.id) => {
                    let t = &harness[&p.id];
                    r.to_slot.push(format!("{md}: {} part:{n} -> harness:{t}", p.id));
                    p.place = Place::Harness(t.clone());
                    format!("harness:{t}")
                }
                Some(k) => {
                    r.to_slot.push(format!("{md}: {} part:{n} -> slot:{k}", p.id));
                    p.place = Place::Slot(k.to_string());
                    p.note = prefix_note(&p.note, &format!("[not in part:{n} yet — implement in the slot]"));
                    format!("slot:{k}")
                }
                None => {
                    r.to_none.push(format!("{md}: {} part:{n} -> none", p.id));
                    p.place = Place::None;
                    p.note = prefix_note(&p.note, &format!("[backlog: part:{n} does not embed it yet]"));
                    "none".into()
                }
            };
            backlog.insert(BacklogItem { part: n, id: p.id.clone(), module: md.clone(), now });
        }
    }
    // backlog items whose part now embeds the id are done
    backlog.retain(|b| !emb.get(&b.part).map(|e| e.contains(&b.id)).unwrap_or(false));
    // 2. owner veto (the owner's own decision, not a backlog move made above)
    let owner_none: BTreeMap<(String, String), Option<String>> = before
        .iter()
        .flat_map(|(md, pl)| pl.iter().filter(|p| p.place == Place::None && !p.note.as_deref().unwrap_or("").starts_with("[backlog:")).map(move |p| ((md.clone(), p.id.clone()), p.note.clone())))
        .collect();
    for (md, pl) in all.iter_mut() {
        for p in pl.iter_mut() {
            let Place::Slot(k) = p.place.clone() else { continue };
            let Some(o) = vocab.slot_owner(&k) else { continue };
            if o == md {
                continue;
            }
            if let Some(on) = owner_none.get(&(o.to_string(), p.id.clone())) {
                r.vetoed.push(format!("{md}: {} slot:{k} -> none (owner {o} rejects it)", p.id));
                let why = on.clone().unwrap_or_default();
                p.place = Place::None;
                p.note = Some(format!("owner card {o} rejects it for slot:{k}: {}", why.trim()).trim_end_matches(": ").to_string());
            }
        }
    }
    // 3. card lists vs placements
    for md in MODULES {
        let Ok(card) = crate::card_coverage::card_ids(root, md) else { continue };
        let cs: BTreeSet<&String> = card.iter().collect();
        let pl = all.entry(md.to_string()).or_default();
        let have: BTreeSet<String> = pl.iter().map(|p| p.id.clone()).collect();
        let n0 = pl.len();
        pl.retain(|p| cs.contains(&p.id));
        if pl.len() != n0 {
            r.dropped_extra.extend(have.iter().filter(|i| !cs.contains(i)).map(|i| format!("{md}: {i}")));
        }
        r.unplaced.extend(card.iter().filter(|i| !have.contains(*i)).map(|i| format!("{md}: {i}")));
    }
    if write {
        for (md, pl) in &all {
            if before.get(md) != Some(pl) {
                save_with_header(&placement_dir.join(format!("{md}.yaml")), pl)?;
                r.files_written.push(format!("{md}.yaml"));
            }
        }
        let bl: Vec<BacklogItem> = backlog.into_iter().collect();
        let txt = format!(
            "# generated by `tfa onto place`: techniques a card placed on an fta-core part that does not embed them.\n# Meanwhile they sit at `now`; when the part embeds one, `tfa onto place` moves it back (edit the placement) and drops the row.\n{}",
            serde_yaml::to_string(&bl).map_err(|e| e.to_string())?
        );
        std::fs::write(root.join(BACKLOG_REL), txt).map_err(|e| e.to_string())?;
    }
    Ok(r)
}

pub fn run(root: &Path, write: bool) -> Res<crate::unit::Outcome> {
    let vocab = Vocab::load(&root.join(crate::native_cli::paths::VOCAB))?;
    let r = reconcile(root, &vocab, &root.join(crate::native_cli::paths::PLACEMENT), &root.join("native/fta-core/parts"), write)?;
    let mut t = format!(
        "place{}: repointed {}, part->slot {}, part->none {}, owner veto {}, dropped (card no longer lists) {}, unplaced {}\n",
        if write { "" } else { " (dry run)" },
        r.repointed.len(),
        r.to_slot.len(),
        r.to_none.len(),
        r.vetoed.len(),
        r.dropped_extra.len(),
        r.unplaced.len()
    );
    for l in r.repointed.iter().chain(&r.to_slot).chain(&r.to_none).chain(&r.vetoed).chain(&r.dropped_extra).chain(&r.unplaced).take(12) {
        t += &format!("  {l}\n");
    }
    if !r.files_written.is_empty() {
        t += &format!("wrote {} and {BACKLOG_REL}\n", r.files_written.join(", "));
    }
    let v = if r.unplaced.is_empty() { "pass" } else { "fail" };
    Ok(crate::unit::Outcome::new(v, serde_json::json!(r), t))
}
