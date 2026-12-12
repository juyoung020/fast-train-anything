//! `.tfa/baseline/spec.yaml` — the computation spec ("what is computed") recorded by the shim during
//! the one baseline run (T0, frozen format; written by `harness/shim/tfa_record.py` (C1), read by
//! `tfa sol` (C2), `tfa contract check` (D1), `tfa native new` (D2), `tfa verify` (F1), the planner
//! agent and workers (read-only). Hand-written example: `harness/tests/fixtures/cartpole_ppo/spec.yaml`.
//!
//! Naming rules shared by the shim, the contract and the native verify module (interfaces.md §3):
//! - truth tensors: `<fn>/in/<arg>@<call>` and `<fn>/out/<pos>@<call>` (`<pos>` = 0,1,.. of the
//!   returned tuple; a single return is `0`; dict args flatten as `<arg>.<key>`; methods record array
//!   attributes of `self` as `self.<attr>`); `<call>` counts calls of that function from 0.
//! - files: `truth/` (reference as run = ref_hi), `truth_lowp/` (same inputs re-run at `--lowp`),
//!   `heldout/seed<s>.safetensors` (other seeds, same tensor names; never shown to workers),
//!   `rng/seed<s>.safetensors`: tensor `<site>@<c>` = the draws that site made during call `<c>` of
//!   its calling function (absent when that call drew nothing), so names are seed-independent.
//! - RNG sites: `<calling function>.<generator method>` (`reset_done.uniform`), with `#2`, `#3` ...
//!   for further call sites of the same method in the same function, in source-line order.
use crate::contract_types::{DType, Dim};
use crate::util::Res;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// A recorded tensor: name, shape (ints, or dim names from `dims`), dtype.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<Dim>,
    pub dtype: DType,
    /// sim_state | obs | reward | done | action | params | opt_state | rollout | stat | ...
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
}

/// A function the shim hooked: its truth tensors are `<name>/in/*@c`, `<name>/out/*@c`.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct StepFn {
    pub name: String,
    /// `file:line` of the definition
    #[serde(rename = "where")]
    pub where_: String,
    /// how often it runs: env_step | minibatch | iteration | once
    pub clock: String,
    /// calls observed during the recording phase
    pub calls: u64,
    /// calls whose inputs/outputs are in truth/ (0..calls_recorded)
    pub calls_recorded: u64,
    /// calls made before the training loop (initial reset): the native build makes them in `setup:`,
    /// so its L2 call `c` is the reference's call `c + calls_before_training`
    #[serde(default, skip_serializing_if = "is_zero")]
    pub calls_before_training: u64,
    pub inputs: Vec<TensorSpec>,
    pub outputs: Vec<TensorSpec>,
}

/// A place the reference draws random numbers.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct RngSite {
    /// `<calling function>.<generator method>`
    pub name: String,
    /// generator method: uniform | random | normal | integers | permutation | choice | ...
    pub kind: String,
    /// dtype of the recorded values
    pub dtype: DType,
    /// `file:line` of the call
    #[serde(rename = "where")]
    pub where_: String,
    /// generator calls recorded (seed 0)
    pub calls: u64,
    /// values recorded (sum over calls)
    pub draws: u64,
    /// distribution arguments as called (e.g. {low: -0.05, high: 0.05})
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<serde_yaml::Value>,
}

/// A quantity L3 compares as a distribution (from `truth/l3.safetensors`).
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Invariant {
    /// tensor name in l3.safetensors: `ep_return`, `ep_len`, or `inv/<name>`
    pub name: String,
    /// per_episode | per_step
    pub kind: String,
    #[serde(default)]
    pub text: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
#[serde(default)]
pub struct Spec {
    /// format version (1)
    pub version: u32,
    /// reference command as run (argv)
    pub entry: Vec<String>,
    /// ppo | sac | dqn | a2c | ... | unknown
    pub algo_guess: String,
    /// recorded float64 state stays within fp32 tolerance over the recorded horizon
    pub fp32_ok: bool,
    /// training steps (iterations) in the recording phase
    pub k: u64,
    pub seeds: Vec<u64>,
    /// what one fta-prof step is: `iteration` (one training iteration = rollout + update)
    pub step_unit: String,
    /// env steps per training step (n_env * t_len for on-policy RL)
    pub env_per_step: u64,
    /// named sizes used in shapes (n_env, t_len, hidden, ...)
    pub dims: BTreeMap<String, Dim>,
    /// the problem size the verification profile must use (contract `dims` must equal these;
    /// `tfa contract check` rejects a smaller problem): n_env, hidden, horizon (t_len), ...
    pub problem_size: BTreeMap<String, i64>,
    /// tensors that persist across training steps
    pub state: Vec<TensorSpec>,
    pub rng_sites: Vec<RngSite>,
    pub step_fns: Vec<StepFn>,
    /// every hyperparameter the reference uses (name -> value)
    pub hyperparameters: BTreeMap<String, serde_yaml::Value>,
    /// network graph (layers, activations, parameter packing), free-form
    pub network: Option<serde_yaml::Value>,
    pub invariants: Vec<Invariant>,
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
