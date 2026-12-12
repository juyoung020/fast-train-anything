//! JSON files one W1 lane writes and another reads in parallel (T0, frozen). Writers may add
//! fields; readers must not require more than declared here (`#[serde(default)]` everywhere).
//!
//! | file | writer | readers |
//! |---|---|---|
//! | `.tfa/baseline/speed.json` [`Speed`] | baseline (C2) | sol, report, flow |
//! | `.tfa/sol.json` [`SolReport`] | sol (C2) | report, audit |
//! | `.tfa/baseline/horizon.json` [`Horizon`] | baseline (C2) | verify |
//! | `verify_in/cases.json` [`StagedCases`] | verify (F1) | native binary (fta-core `VerifyHarness`, A4) |
//! | `verify_out/DONE` [`VerifyDone`] | native binary | verify, fta-prof `--hold-until` |
//! | `.tfa/verify.json` [`VerifyReport`] | verify (F1) | report, flow, bisect |
//! | `.tfa/bisect.json` [`BisectReport`] | bisect (F2) | report, flow |
//! | `.tfa/train_eq.json` [`TrainEq`] | train-eq (F3) | report, flow |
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

/// `.tfa/baseline/speed.json` and the end-measurement equivalent (G1 reads `.tfa/final/prof/summary.json` directly).
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct Speed {
    pub steps_per_s: f64,
    pub env_steps_per_s: f64,
    pub step_median_us: f64,
    pub env_per_step: u64,
    /// measure-phase steps used for the statistics
    pub measure_steps: u64,
    /// ok | low | shared-gpu
    pub confidence: String,
    /// fta-prof `measurement.stop`
    pub stop: String,
    /// seconds spent in the recording (hold) phase
    pub hold_s: f64,
    /// project-relative fta-prof output dir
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
    /// memory | compute | latency
    pub bound: String,
}

/// `.tfa/sol.json`
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct SolReport {
    pub device: Device,
    /// one training step (iteration)
    pub per_step: Cost,
    pub per_env_step: Cost,
    /// lower bound of one training step on this device
    pub min_step_s: f64,
    pub max_env_steps_per_s: f64,
    pub baseline_env_steps_per_s: Option<f64>,
    /// max_env_steps_per_s / baseline_env_steps_per_s
    pub max_speedup_x: Option<f64>,
    /// per contract kernel (empty without a contract)
    pub kernels: Vec<KernelBound>,
    pub notes: Vec<String>,
}

/// `.tfa/baseline/horizon.json`: how long a trajectory stays comparable exactly (L2), measured by replaying
/// the reference with recorded RNG and a 1-ulp perturbation of the initial state.
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct Horizon {
    pub seed: u64,
    pub perturb_ulp: u32,
    /// calls (of the env-step function) before the perturbed run leaves tolerance; min over tensors
    pub h: u64,
    /// per truth name (`<fn>/<in|out>/<name>`)
    pub per_name: BTreeMap<String, u64>,
}

/// One staged case: inputs only; the native binary runs `run` and writes `outputs`.
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct StagedCase {
    /// `<l1 case>`, `<l1 case>~env<e>` (env e perturbed, for batch independence), `<l1 case>~h<s>`
    /// (held-out seed s), `l2/seed<s>`, `l3`
    pub name: String,
    /// L1 | L2 | L3
    pub layer: String,
    pub module: String,
    /// kernels in order (L1); empty for L2/L3 (the binary runs its training iteration)
    pub run: Vec<String>,
    /// buffer -> `<file>#<tensor>` relative to verify_in/ (already in logical row-major layout)
    pub inputs: BTreeMap<String, String>,
    /// buffers (L1) or truth names (L2) the binary writes to `verify_out/<case>.safetensors`;
    /// the binary prefills them with sentinels (NaN / 0xA5 bytes) before running the case
    pub outputs: Vec<String>,
    /// L2/L3: training iterations to run
    pub iters: u64,
    pub seed: u64,
}

/// `verify_in/cases.json`
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct StagedCases {
    pub cases: Vec<StagedCase>,
    /// modules whose slots replay recorded boundary tensors (`FTA_REPLAY_MODULES`); tensors under `replay/`
    pub replay: Vec<String>,
    /// RNG records for injection (directory relative to verify_in/)
    pub rng_dir: String,
}

/// `verify_out/DONE`
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct VerifyDone {
    pub cases_run: Vec<String>,
    pub flags_off: Vec<String>,
    pub replay: Vec<String>,
    pub deterministic: bool,
    pub device: String,
    /// cases that raised an error in the binary (name -> message)
    pub errors: BTreeMap<String, String>,
}

/// First failing element, the payload of the one-line FAIL message.
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct Mismatch {
    pub layer: String,
    pub case: String,
    pub module: String,
    /// contract buffer name (None for L3 statistics)
    pub buffer: Option<String>,
    /// tensor key compared
    pub tensor: String,
    /// call / step index for L2
    pub step: Option<u64>,
    pub env: Option<u64>,
    pub index: Vec<u64>,
    pub got: f64,
    pub want: f64,
    pub err: f64,
    /// the limit it exceeded, e.g. 2 * ref_lowp err
    pub limit: f64,
    /// owner file to look at (from the contract module dir)
    pub owner: String,
    pub reproduce: String,
    pub hint: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct LayerResult {
    /// pass | fail | skipped
    pub verdict: String,
    pub summary: String,
    pub details: J,
}

/// `.tfa/verify.json`
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct VerifyReport {
    /// pass | fail
    pub verdict: String,
    /// "L1" | "L2" | "L3" -> result
    pub layers: BTreeMap<String, LayerResult>,
    pub first_mismatch: Option<Mismatch>,
    /// RNG site that was drawn natively instead of injected, when that explains the mismatch
    pub rng_site: Option<String>,
    pub flags_off: Vec<String>,
    pub replay: Vec<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct Trial {
    pub flags_off: Vec<String>,
    pub replay: Vec<String>,
    /// pass | fail
    pub verdict: String,
}

/// `.tfa/bisect.json`
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct BisectReport {
    /// found | clean (all pass) | unresolved (fails with everything off / replayed)
    pub verdict: String,
    /// flags | modules
    pub by: String,
    /// minimal failing set (flag names or module names)
    pub culprits: Vec<String>,
    /// fastest configuration that passes: flags to keep off
    pub fastest_passing_flags_off: Option<Vec<String>>,
    pub tried: Vec<Trial>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct EqSide {
    /// final metric per seed
    pub native: Vec<f64>,
    pub reference: Vec<f64>,
    pub native_wall_s: Vec<f64>,
    pub reference_wall_s: Vec<f64>,
}

/// `.tfa/train_eq.json`
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(default)]
pub struct TrainEq {
    /// pending | running | pass | fail
    pub verdict: String,
    pub metric: String,
    pub delta: f64,
    pub seeds: u32,
    pub samples: u64,
    /// same number of env samples: non-inferiority of native vs reference
    pub same_samples: EqSide,
    pub noninferior: Option<bool>,
    /// same wall-clock budget: native metric reached in the reference's wall time
    pub same_wallclock: Option<EqSide>,
    /// background job name (tfa job status <job>)
    pub job: Option<String>,
    pub bisect: Option<BisectReport>,
}
