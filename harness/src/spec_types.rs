use crate::contract_types::{DType, Dim};
use crate::util::Res;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<Dim>,
    pub dtype: DType,
        #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct StepFn {
    pub name: String,
        #[serde(rename = "where")]
    pub where_: String,
        pub clock: String,
        pub calls: u64,
        pub calls_recorded: u64,
            #[serde(default, skip_serializing_if = "is_zero")]
    pub calls_before_training: u64,
    pub inputs: Vec<TensorSpec>,
    pub outputs: Vec<TensorSpec>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct RngSite {
        pub name: String,
        pub kind: String,
        pub dtype: DType,
        #[serde(rename = "where")]
    pub where_: String,
        pub calls: u64,
        pub draws: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<serde_yaml::Value>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Invariant {
        pub name: String,
        pub kind: String,
    #[serde(default)]
    pub text: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
#[serde(default)]
pub struct Spec {
        pub version: u32,
        pub entry: Vec<String>,
        pub algo_guess: String,
        pub fp32_ok: bool,
        pub k: u64,
    pub seeds: Vec<u64>,
        pub step_unit: String,
        pub env_per_step: u64,
        pub dims: BTreeMap<String, Dim>,
            pub problem_size: BTreeMap<String, i64>,
        pub state: Vec<TensorSpec>,
    pub rng_sites: Vec<RngSite>,
    pub step_fns: Vec<StepFn>,
        pub hyperparameters: BTreeMap<String, serde_yaml::Value>,
        pub network: Option<serde_yaml::Value>,
    pub invariants: Vec<Invariant>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_yaml::Value>,
}

impl Spec {
    pub fn load(path: &Path) -> Res<Spec> {
        let t = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_yaml::from_str(&t).map_err(|e| format!("{}: {e}", path.display()))
    }
    pub fn save(&self, path: &Path) -> Res {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        std::fs::write(path, serde_yaml::to_string(self).map_err(|e| e.to_string())?).map_err(|e| format!("{}: {e}", path.display()))
    }
    pub fn step_fn(&self, name: &str) -> Option<&StepFn> {
        self.step_fns.iter().find(|f| f.name == name)
    }
    pub fn rng_site(&self, name: &str) -> Option<&RngSite> {
        self.rng_sites.iter().find(|s| s.name == name)
    }
}

fn is_zero(v: &u64) -> bool {
    *v == 0
}
