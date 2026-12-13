//! fields; readers must not require more than declared here (`#[serde(default)]` everywhere).
//! |---|---|---|
use crate::util::Res;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value as J;
use std::collections::BTreeMap;
use std::path::Path;

pub fn load<T: DeserializeOwned>(p: &Path) -> Res<T> {
    let t = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    serde_json::from_str(&t).map_err(|e| format!("{}: {e}", p.display()))
}
pub fn save<T: Serialize>(p: &Path, v: &T) -> Res {
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    std::fs::write(p, serde_json::to_string_pretty(v).map_err(|e| e.to_string())? + "\n").map_err(|e| format!("{}: {e}", p.display()))
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct Speed {
    pub steps_per_s: f64,
    pub env_steps_per_s: f64,
    pub step_median_us: f64,
    pub env_per_step: u64,
        pub measure_steps: u64,
        pub confidence: String,
        pub stop: String,
        pub hold_s: f64,
        pub prof_dir: String,
    pub gpu_other_processes: Vec<J>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct Device {
    pub name: String,
    pub sm: u32,
    pub peak_bw_gbs: f64,
    pub peak_tflops_fp32: f64,
    pub peak_tflops_bf16: f64,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct Cost {
    pub flops: f64,
    pub bytes: f64,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct KernelBound {
    pub kernel: String,
    pub module: String,
    pub flops: f64,
    pub bytes: f64,
    pub min_time_us: f64,
    pub bound: String,
    pub launches_per_step: f64,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct SolReport {
    pub device: Device,
        pub per_step: Cost,
    pub per_env_step: Cost,
        pub min_step_s: f64,
    pub max_env_steps_per_s: f64,
    pub baseline_env_steps_per_s: Option<f64>,
        pub max_speedup_x: Option<f64>,
        pub kernels: Vec<KernelBound>,
    pub notes: Vec<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct Horizon {
    pub seed: u64,
    pub perturb_ulp: u32,
        pub h: u64,
        pub per_name: BTreeMap<String, u64>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct StagedCase {
            pub name: String,
        pub layer: String,
    pub module: String,
        pub run: Vec<String>,
        pub inputs: BTreeMap<String, String>,
            pub outputs: Vec<String>,
        pub iters: u64,
    pub seed: u64,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct StagedCases {
    pub cases: Vec<StagedCase>,
        pub replay: Vec<String>,
        pub rng_dir: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct VerifyDone {
    pub cases_run: Vec<String>,
    pub flags_off: Vec<String>,
    pub replay: Vec<String>,
    pub deterministic: bool,
    pub device: String,
        pub errors: BTreeMap<String, String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct Mismatch {
    pub layer: String,
    pub case: String,
    pub module: String,
        pub buffer: Option<String>,
        pub tensor: String,
        pub step: Option<u64>,
    pub env: Option<u64>,
    pub index: Vec<u64>,
    pub got: f64,
    pub want: f64,
    pub err: f64,
        pub limit: f64,
        pub owner: String,
    pub reproduce: String,
    pub hint: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct LayerResult {
        pub verdict: String,
    pub summary: String,
    pub details: J,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct VerifyReport {
        pub verdict: String,
        pub layers: BTreeMap<String, LayerResult>,
    pub first_mismatch: Option<Mismatch>,
        pub rng_site: Option<String>,
    pub flags_off: Vec<String>,
    pub replay: Vec<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct Trial {
    pub flags_off: Vec<String>,
    pub replay: Vec<String>,
        pub verdict: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct BisectReport {
        pub verdict: String,
        pub by: String,
        pub culprits: Vec<String>,
        pub fastest_passing_flags_off: Option<Vec<String>>,
    pub tried: Vec<Trial>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct EqSide {
        pub native: Vec<f64>,
    pub reference: Vec<f64>,
    pub native_wall_s: Vec<f64>,
    pub reference_wall_s: Vec<f64>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct TrainEq {
        pub verdict: String,
    pub metric: String,
    pub delta: f64,
    pub seeds: u32,
    pub samples: u64,
        pub same_samples: EqSide,
    pub noninferior: Option<bool>,
        pub same_wallclock: Option<EqSide>,
        pub job: Option<String>,
    pub bisect: Option<BisectReport>,
}
