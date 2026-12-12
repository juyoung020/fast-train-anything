//! Technique placement (`ontology/cards/placement/<module>.yaml`) and the vocabulary it uses
//! (`ontology/cards/vocab.yaml`) (T0, frozen; R3, R6).
//!
//! Placement decides once, at plugin-build time, where each card technique is applied:
//! - `part:<p>` — built into fta-core part `<p>` (must be in that part's `parts/<p>.yaml` `embeds`)
//! - `generator:<f>` — the skeleton generator builds it in (feature `<f>`)
//! - `slot:<kind>` — on the menu at the top of every kernel slot of that kind
//! - `repair:<rule>` — on the repair menu when the end measurement reports fta-prof rule `<rule>`
//! - `harness:<tool>` — applied by our own tooling (fta-prof, tfa verify/baseline/bisect/report/lint/audit),
//!   not by native code; technique-wide (one tool for every card that places it)
//! - `v2` — LLM-domain (out of v1)  · `none` — no training-speed effect (note says why)
//!
//! File format: a YAML list `[{id, place, note?}, ...]`.
use crate::util::Res;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Place {
    Part(String),
    Generator(String),
    Slot(String),
    Repair(String),
    Harness(String),
    V2,
    None,
}

impl std::str::FromStr for Place {
    type Err = String;
    fn from_str(s: &str) -> Result<Place, String> {
        let s = s.trim();
        match s {
            "v2" => return Ok(Place::V2),
            "none" => return Ok(Place::None),
            _ => {}
        }
        let (k, v) = s.split_once(':').ok_or(format!("place `{s}`: expected part:<p> | generator:<f> | slot:<kind> | repair:<rule> | harness:<tool> | v2 | none"))?;
        let v = v.trim();
        if v.is_empty() {
            return Err(format!("place `{s}`: empty name"));
        }
        Ok(match k.trim() {
            "part" => Place::Part(v.into()),
            "generator" => Place::Generator(v.into()),
            "slot" => Place::Slot(v.into()),
            "repair" => Place::Repair(v.into()),
            "harness" => Place::Harness(v.into()),
            _ => return Err(format!("place `{s}`: unknown kind `{k}`")),
        })
    }
}

impl std::fmt::Display for Place {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Place::Part(p) => write!(f, "part:{p}"),
            Place::Generator(p) => write!(f, "generator:{p}"),
            Place::Slot(p) => write!(f, "slot:{p}"),
            Place::Repair(p) => write!(f, "repair:{p}"),
            Place::Harness(p) => write!(f, "harness:{p}"),
            Place::V2 => write!(f, "v2"),
            Place::None => write!(f, "none"),
        }
    }
}

impl Serialize for Place {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}
impl<'de> Deserialize<'de> for Place {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Place, D::Error> {
        String::deserialize(d)?.parse().map_err(serde::de::Error::custom)
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Placement {
    /// technique id (ontology/index.json / the module card)
    pub id: String,
    pub place: Place,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

pub fn load_placement(p: &Path) -> Res<Vec<Placement>> {
    let t = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    serde_yaml::from_str(&t).map_err(|e| format!("{}: {e}", p.display()))
}
pub fn save_placement(p: &Path, v: &[Placement]) -> Res {
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    std::fs::write(p, serde_yaml::to_string(v).map_err(|e| e.to_string())?).map_err(|e| format!("{}: {e}", p.display()))
}

/// One vocabulary word with a one-line meaning.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Word {
    pub name: String,
    pub text: String,
    /// parts: the fta-core task that builds it (A1..A4)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    /// slot kinds: the module card that owns the kind
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub module: Option<String>,
    /// parts: the slot kind where a worker implements a technique the part does not embed (yet)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<String>,
}

/// `ontology/cards/vocab.yaml`
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Vocab {
    /// fta-core part names
    pub parts: Vec<Word>,
    /// skeleton generator features
    pub generator: Vec<Word>,
    /// kernel slot kinds (contract `kernels[].slot`)
    pub slot_kinds: Vec<Word>,
    /// our tools that apply `harness:<tool>` techniques
    #[serde(default)]
    pub harness: Vec<Word>,
}

impl Vocab {
    pub fn load(p: &Path) -> Res<Vocab> {
        let t = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
        serde_yaml::from_str(&t).map_err(|e| format!("{}: {e}", p.display()))
    }
    pub fn has_part(&self, n: &str) -> bool {
        self.parts.iter().any(|w| w.name == n)
    }
    pub fn has_generator(&self, n: &str) -> bool {
        self.generator.iter().any(|w| w.name == n)
    }
    pub fn has_slot(&self, n: &str) -> bool {
        self.slot_kinds.iter().any(|w| w.name == n)
    }
    /// owning module card of a slot kind
    pub fn slot_owner(&self, kind: &str) -> Option<&str> {
        self.slot_kinds.iter().find(|w| w.name == kind).and_then(|w| w.module.as_deref())
    }
    /// fallback slot kind of a part
    pub fn part_slot(&self, part: &str) -> Option<&str> {
        self.parts.iter().find(|w| w.name == part).and_then(|w| w.slot.as_deref())
    }
    pub fn has_harness(&self, n: &str) -> bool {
        self.harness.iter().any(|w| w.name == n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn place_strings() {
        for s in ["part:philox", "generator:single_graph", "slot:integrator", "repair:host-sync-in-loop", "harness:fta_prof", "v2", "none"] {
            assert_eq!(s.parse::<Place>().unwrap().to_string(), s);
        }
        assert!("bogus".parse::<Place>().is_err());
        assert!("part:".parse::<Place>().is_err());
        assert!("lane:x".parse::<Place>().is_err());
    }
}
