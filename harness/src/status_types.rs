use crate::util::Res;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

pub const WRITER: &str = "tfa verify";

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CaseStatus {
        pub name: String,
        pub layer: String,
    pub pass: bool,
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
        pub modules: BTreeMap<String, ModuleStatus>,
        pub written_by: String,
        pub at: u64,
}

impl Status {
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
