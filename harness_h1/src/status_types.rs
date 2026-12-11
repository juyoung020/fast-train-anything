//! `native/status.json` — the completion state of the build (T0, frozen; R11).
//!
//! Created by `tfa native new` with every case `pass: false`; afterwards written **only** by
//! `tfa verify` (the hook blocks every other writer). Workers read it; the flow decides its next
//! step from it.
use crate::util::Res;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// Value of [`Status::written_by`].
pub const WRITER: &str = "tfa verify";

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CaseStatus {
    /// case name (contract `l1_cases[].name`, or `l2/seed<s>`, `l3`)
    pub name: String,
    /// L1 | L2 | L3
    pub layer: String,
    pub pass: bool,
    /// the R8 FAIL line of the last failing run
    #[serde(default)]
    pub last_fail: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct ModuleStatus {
    pub cases: Vec<CaseStatus>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Status {
    /// module -> its cases; whole-program L2/L3 cases sit under the module `runner`
    pub modules: BTreeMap<String, ModuleStatus>,
    /// always [`WRITER`]
    pub written_by: String,
    /// unix seconds of the last write
    pub at: u64,
}

impl Status {
    /// Every case of every module passes (and there is at least one case).
    pub fn all_pass(&self) -> bool {
        let mut n = 0;
        for m in self.modules.values() {
            for c in &m.cases {
                if !c.pass {
                    return false;
                }
                n += 1;
            }
        }
        n > 0
    }
    pub fn module_pass(&self, module: &str) -> bool {
        self.modules.get(module).map(|m| !m.cases.is_empty() && m.cases.iter().all(|c| c.pass)).unwrap_or(false)
    }
    pub fn load(p: &Path) -> Res<Status> {
        crate::result_types::load(p)
    }
    pub fn save(&self, p: &Path) -> Res {
        crate::result_types::save(p, self)
    }
}
