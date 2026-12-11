//! `.tfa/audit.json` (repair items from the end measurement) and `.tfa/lint.json` (T0, frozen).
//! Written by `tfa card audit` (E3) / `tfa native lint` (E4); read by the report (G1), the flow (H1)
//! and repair agents.
use crate::util::Res;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// Achieved speed-of-light of one kernel (from fta-prof `sol_table`).
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct SolCell {
    pub bw_pct: f64,
    pub flops_pct: f64,
    /// memory | compute | latency
    pub bound: String,
}

/// One repair item for the module that owns the kernel (or the finding's module).
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AuditItem {
    pub module: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<String>,
    /// slot kind of that kernel (contract `slot`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<String>,
    /// fta-prof finding (rule) id, e.g. `host-sync-in-loop`
    pub finding: String,
    /// fraction of step time (items exist only for severity >= --min-severity)
    pub severity: f64,
    /// repair menu: technique ids = (fta-prof mapping ∪ placement `repair:<rule>`), minus ids no card applies in v1 and slot techniques of other kinds (E3)
    pub techniques: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sol: Option<SolCell>,
    /// fta-prof evidence text, clipped to 400 chars
    pub evidence: String,
    /// `slot` = fixable inside one kernel body (repair agent edits the slot file);
    /// `structural` = the gap comes from the contract's split (launch-latency across many kernels,
    /// intermediate traffic between kernels, host round trips, idle gaps): the planner re-splits the
    /// contract and `tfa native new --force` regenerates (surviving slot bodies kept).
    #[serde(default = "slot_level")]
    pub level: String,
}

fn slot_level() -> String {
    "slot".into()
}

/// Finding rules whose cause is the program's structure (kernel split, launches, host round trips),
/// never one slot body.
pub const STRUCTURAL_RULES: &[&str] = &[
    "small-kernel-launch-bound", "cuda-graph-candidate", "graph-reinstantiate", "gpu-idle", "host-sync-in-loop",
    "h2d-in-step", "alloc-in-step", "memcpy-pageable", "python-overhead", "data-loader-stall", "comm-exposed",
];

/// `structural` when the rule is structural or no single kernel owns the finding; else `slot`.
pub fn finding_level(rule: &str, kernel: Option<&str>) -> &'static str {
    if STRUCTURAL_RULES.contains(&rule) || kernel.is_none() { "structural" } else { "slot" }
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
    /// module -> its repair items, highest severity first (modules without items are absent)
    pub items: BTreeMap<String, Vec<AuditItem>>,
    /// copy of fta-prof `summary.json` `sol_table` (context for repair agents; no pass/fail)
    #[serde(default)]
    pub sol_table: Vec<serde_json::Value>,
}

impl Audit {
    /// Items that need the planner (re-split the contract) rather than a slot repair.
    pub fn structural(&self) -> Vec<&AuditItem> {
        self.items.values().flatten().filter(|i| i.level == "structural").collect()
    }
}

/// The only `tfa native lint` rules (dependence only; unfinished code is caught by the verifier's
/// sentinels, not by words).
pub const LINT_RULES: &[&str] = &["spawns-python", "links-framework", "reads-reference", "reads-truth"];

/// One `tfa native lint` hit.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct LintHit {
    /// path relative to the linted dir, `/` separators
    pub file: String,
    /// 1-based
    pub line: u32,
    /// one of [`LINT_RULES`]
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

impl Audit {
    pub fn load(p: &Path) -> Res<Audit> {
        crate::result_types::load(p)
    }
    pub fn save(&self, p: &Path) -> Res {
        crate::result_types::save(p, self)
    }
}
impl Lint {
    pub fn load(p: &Path) -> Res<Lint> {
        crate::result_types::load(p)
    }
    pub fn save(&self, p: &Path) -> Res {
        crate::result_types::save(p, self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn audit_json_shape() {
        let a = Audit {
            verdict: AuditVerdict::Repair,
            items: [("runner".to_string(), vec![AuditItem { module: "runner".into(), kernel: Some("policy_fwd".into()), slot: Some("mlp".into()), finding: "small-kernel-launch-bound".into(), severity: 0.3, techniques: vec!["cuda-graph-capture".into()], sol: Some(SolCell { bw_pct: 3.0, flops_pct: 1.0, bound: "latency".into() }), evidence: "e".into(), level: "structural".into() }])].into(),
            sol_table: vec![],
        };
        let v = serde_json::to_value(&a).unwrap();
        assert_eq!(v["verdict"], "repair");
        assert_eq!(v["items"]["runner"][0]["sol"]["bound"], "latency");
        assert_eq!(serde_json::from_value::<Audit>(v).unwrap(), a);
    }
}
