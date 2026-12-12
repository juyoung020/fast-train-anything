//! Card records, audit items, lint hits and the JSON files built from them (T0, frozen).
//!
//! The audit is result-driven: end-measurement findings and per-kernel SOL gaps become repair
//! items ([`AuditItem`]). The per-technique record ([`Record`], `tfa card init/check`) is the
//! current plan's E2 format and may be dropped by the plan revision; nothing else depends on it.
//! - `native/cards/<module>.record.yaml` = [`Record`] (written by `tfa card init`, completed by the
//!   module agent, checked by `tfa card check`).
//! - `.tfa/card_check.json` = [`CardCheck`], `.tfa/audit.json` = [`Audit`], `.tfa/lint.json` = [`Lint`]
//!   (read by `tfa report --native` and `tfa go --flow native`).
use crate::util::Res;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Applied,
    Na,
    Todo,
}

/// One technique id of the module card.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub id: String,
    pub status: Status,
    /// `applied`: `["<path>:<line>", ...]`, paths relative to the project root
    /// (e.g. `native/sim/src/step.cu:42`, `native/fta-core/src/optim.rs:10`)
    #[serde(rename = "where", default, skip_serializing_if = "Vec::is_empty")]
    pub where_: Vec<String>,
    /// `na`: condition id from `ontology/cards/conditions.yaml` (e.g. `multi-gpu-only`, `superseded-by:<id>`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cond: Option<String>,
    /// `na`: one line why
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// `native/cards/<module>.record.yaml`
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Record {
    pub module: String,
    /// [`card_sha`] of `ontology/cards/<module>.md` when the record was initialized
    pub card_sha: String,
    pub entries: Vec<Entry>,
}

impl Record {
    pub fn load(path: &Path) -> Res<Record> {
        let t = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_yaml::from_str(&t).map_err(|e| format!("{}: {e}", path.display()))
    }
    pub fn save(&self, path: &Path) -> Res {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        let t = serde_yaml::to_string(self).map_err(|e| e.to_string())?;
        std::fs::write(path, t).map_err(|e| format!("{}: {e}", path.display()))
    }
    /// `<records dir>/<module>.record.yaml`
    pub fn path(records_dir: &Path, module: &str) -> std::path::PathBuf {
        records_dir.join(format!("{module}.record.yaml"))
    }
}

/// Hash that pins a record to a card version: sha256 hex of the card text with CRLF -> LF.
pub fn card_sha(card_text: &str) -> String {
    crate::util::sha256(card_text.replace("\r\n", "\n").as_bytes())
}

/// Technique ids on a card: the `- [ ] <id> ...` lines of `ontology/cards/<module>.md`, in file order.
pub fn card_ids(card_text: &str) -> Vec<String> {
    card_text.lines().filter_map(|l| l.strip_prefix("- [ ] ")).filter_map(|l| l.split_whitespace().next()).map(String::from).collect()
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditKind {
    /// a finding points at a technique the record marks `na`
    #[serde(rename = "finding-vs-na")]
    FindingVsNa,
    /// a finding points at a technique missing from the record (or `todo`)
    #[serde(rename = "finding-vs-missing")]
    FindingVsMissing,
    /// a contract kernel runs far below its speed-of-light bound; `technique_id` = one technique of
    /// the menu for that kernel's bound (memory/compute/latency) and parts
    #[serde(rename = "sol-gap")]
    SolGap,
}

/// One repair item for the module that owns it.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AuditItem {
    pub kind: AuditKind,
    pub module: String,
    pub technique_id: String,
    /// fta-prof finding id (rule), e.g. `host-sync-in-loop`
    pub finding: String,
    /// finding severity = fraction of step time (items exist only for severity >= --min-severity)
    pub severity: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<String>,
    /// the finding's evidence text (fta-prof), clipped to 400 chars
    pub evidence: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum AuditVerdict {
    Clean,
    Repair,
}

/// `.tfa/audit.json`
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Audit {
    pub verdict: AuditVerdict,
    /// module -> its repair items (modules without items are absent)
    pub items: BTreeMap<String, Vec<AuditItem>>,
    /// copy of fta-prof `summary.json` `sol_table` (context for repair agents; no pass/fail)
    #[serde(default)]
    pub sol_table: Vec<serde_json::Value>,
}

/// One `tfa native lint` hit.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct LintHit {
    /// path relative to the linted dir, `/` separators
    pub file: String,
    /// 1-based
    pub line: u32,
    /// rule id, e.g. `spawns-python`, `links-torch`, `stub-marker`, `scope-marker`, `truth-outside-verify`
    pub rule: String,
    /// the offending line, trimmed, clipped to 200 chars
    pub text: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum PassFail {
    Pass,
    Fail,
}

/// `.tfa/lint.json`
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Lint {
    pub verdict: PassFail,
    pub hits: Vec<LintHit>,
}

/// One `tfa card check` problem.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    /// technique id (or `-` for record-level problems such as a stale card_sha)
    pub id: String,
    pub problem: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
pub struct ModuleCheck {
    pub verdict: Option<PassFail>,
    pub problems: Vec<Problem>,
    pub applied: usize,
    pub na: usize,
    pub todo: usize,
    /// na count per condition id
    pub na_by_cond: BTreeMap<String, usize>,
}

/// `.tfa/card_check.json` (merged: a single-module check updates only that module's entry)
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct CardCheck {
    pub verdict: PassFail,
    pub modules: BTreeMap<String, ModuleCheck>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn record_yaml_roundtrip() {
        let y = "module: sim\ncard_sha: ab12\nentries:\n- id: cuda-graphs\n  status: applied\n  where: [native/runner/src/graph.rs:12]\n- id: nccl-allreduce\n  status: na\n  cond: multi-gpu-only\n  reason: one GPU\n- id: x\n  status: todo\n";
        let r: Record = serde_yaml::from_str(y).unwrap();
        assert_eq!(r.entries[0].where_, vec!["native/runner/src/graph.rs:12"]);
        assert_eq!(r.entries[1].status, Status::Na);
        let back: Record = serde_yaml::from_str(&serde_yaml::to_string(&r).unwrap()).unwrap();
        assert_eq!(back, r);
        assert_eq!(card_sha("a\r\nb\n"), card_sha("a\nb\n"));
        assert_eq!(card_ids("# t\n- [ ] cuda-graphs — x\n- [ ] arena — y\n"), vec!["cuda-graphs", "arena"]);
        let a = serde_json::to_value(AuditItem { kind: AuditKind::FindingVsNa, module: "runner".into(), technique_id: "cuda-graphs".into(), finding: "small-kernel-launch-bound".into(), severity: 0.3, kernel: None, evidence: "e".into() }).unwrap();
        assert_eq!(a["kind"], "finding-vs-na");
    }
}
