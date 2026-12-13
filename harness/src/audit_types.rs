use crate::util::Res;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct SolCell {
    pub bw_pct: f64,
    pub flops_pct: f64,
        pub bound: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AuditItem {
    pub module: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<String>,
        pub finding: String,
        pub severity: f64,
        pub techniques: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sol: Option<SolCell>,
        pub evidence: String,
                    #[serde(default = "slot_level")]
    pub level: String,
}

fn slot_level() -> String {
    "slot".into()
}

pub const STRUCTURAL_RULES: &[&str] = &[
    "small-kernel-launch-bound", "cuda-graph-candidate", "graph-reinstantiate", "gpu-idle", "host-sync-in-loop",
    "h2d-in-step", "alloc-in-step", "memcpy-pageable", "python-overhead", "data-loader-stall", "comm-exposed",
];

pub fn finding_level(rule: &str, kernel: Option<&str>) -> &'static str {
    if STRUCTURAL_RULES.contains(&rule) || kernel.is_none() { "structural" } else { "slot" }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum AuditVerdict {
    Clean,
    Repair,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Audit {
    pub verdict: AuditVerdict,
        pub items: BTreeMap<String, Vec<AuditItem>>,
        #[serde(default)]
    pub sol_table: Vec<serde_json::Value>,
}

impl Audit {
        pub fn structural(&self) -> Vec<&AuditItem> {
        self.items.values().flatten().filter(|i| i.level == "structural").collect()
    }
}

pub const LINT_RULES: &[&str] = &["spawns-python", "links-framework", "reads-reference", "reads-truth", "comment", "module-import"];

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct LintHit {
        pub file: String,
        pub line: u32,
        pub rule: String,
        pub text: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum PassFail {
    Pass,
    Fail,
}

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
