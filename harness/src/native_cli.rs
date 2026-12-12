//! Frozen CLI surface of the native-rebuild commands (T0).
//!
//! Every new subcommand's flags live here, so `main.rs`/`mcp.rs` never change when a W1 lane fills
//! its module. A lane implements `pub fn run(env: &Env, a: &<X>Args) -> Res<Outcome>` (`hook::run`
//! returns an exit code instead) in its own file. Need another flag? Ask the T0 owner; do not edit.
//!
//! Paths: every relative path is relative to the project directory (`--project`, default cwd);
//! resolve with [`Env::path`]. Defaults follow the `.tfa/` layout in `interfaces.md` ([`paths`]).
use crate::util::Res;
use clap::Args;
use std::path::{Path, PathBuf};

/// Default file locations (project-relative). See interfaces.md "`.tfa/` layout".
pub mod paths {
    pub const BASELINE: &str = ".tfa/baseline";
    pub const BASELINE_PROF: &str = ".tfa/baseline/prof";
    pub const SPEC: &str = ".tfa/baseline/spec.yaml";
    pub const TRUTH: &str = ".tfa/baseline/truth";
    pub const TRUTH_LOWP: &str = ".tfa/baseline/truth_lowp";
    pub const RNG: &str = ".tfa/baseline/rng";
    pub const SPEED: &str = ".tfa/baseline/speed.json";
    pub const STEPS_FILE: &str = ".tfa/baseline/steps.txt";
    pub const HORIZON: &str = ".tfa/baseline/horizon.json";
    pub const SOL: &str = ".tfa/sol.json";
    pub const NATIVE: &str = "native";
    pub const CONTRACT: &str = "native/contract.yaml";
    pub const RUN: &str = "native/run";
    pub const FINAL_PROF: &str = ".tfa/final/prof";
    pub const HELDOUT: &str = ".tfa/baseline/heldout";
    pub const QUESTIONS: &str = ".tfa/baseline/questions.jsonl";
    pub const VERIFY_IN: &str = "verify_in";
    pub const VERIFY_OUT: &str = "verify_out";
    pub const STATUS: &str = "native/status.json";
    pub const VERIFY: &str = ".tfa/verify.json";
    pub const BISECT: &str = ".tfa/bisect.json";
    pub const AUDIT: &str = ".tfa/audit.json";
    pub const LINT: &str = ".tfa/lint.json";
    pub const TRAIN_EQ: &str = ".tfa/train_eq.json";
    pub const FLOW: &str = ".tfa/flow.json";
    pub const REPORT_MD: &str = ".tfa/REPORT.md";
    pub const REPORT_JSON: &str = ".tfa/report.json";
    pub const WORKTREES: &str = ".tfa/wt";
    /// plugin-root relative
    pub const VOCAB: &str = "ontology/cards/vocab.yaml";
    /// plugin-root relative
    pub const PLACEMENT: &str = "ontology/cards/placement";
    pub const EVAL_PROJECTS: &str = "evals/projects";
    pub const EVAL_RESULTS: &str = "evals/results";
}

/// The seven runtime modules of a generated native project, in flow order. Only modules that own at
/// least one kernel slot in the contract get a worker agent.
pub const MODULES: &[&str] = &["sim", "obs", "policy", "algo", "runner", "datapath", "verify"];

/// Context handed to every native command.
#[derive(Debug, Clone)]
pub struct Env {
    /// project directory (`--project`, default cwd): holds `.tfa/` and `native/`
    pub project: PathBuf,
    /// `--root` if given (plugin/ontology root); use [`Env::plugin_root`] to resolve
    pub root: Option<PathBuf>,
    /// `--json` was given (the Outcome is printed as JSON by main; commands need not care)
    pub json: bool,
}

impl Env {
    /// Resolve a project-relative path (absolute paths pass through).
    pub fn path(&self, p: impl AsRef<Path>) -> PathBuf {
        let p = p.as_ref();
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.project.join(p)
        }
    }

    /// Plugin root = the directory holding `ontology/vocab.yaml` (also `native/fta-core`,
    /// `native/templates`, `harness/shim`, `tools/`). Search order: `--root`, `$CLAUDE_PLUGIN_ROOT`,
    /// ancestors of the cwd, ancestors of the `tfa` executable.
    pub fn plugin_root(&self) -> Res<PathBuf> {
        let ok = |d: &Path| d.join("ontology").join("vocab.yaml").exists();
        if let Some(r) = &self.root {
            return if ok(r) { Ok(r.clone()) } else { Err(format!("--root {}: no ontology/vocab.yaml there", r.display())) };
        }
        if let Some(r) = std::env::var_os("CLAUDE_PLUGIN_ROOT").map(PathBuf::from) {
            if ok(&r) {
                return Ok(r);
            }
        }
        let starts = [std::env::current_dir().ok(), std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf))];
        for s in starts.into_iter().flatten() {
            let mut d = s;
            loop {
                if ok(&d) {
                    return Ok(d);
                }
                if !d.pop() {
                    break;
                }
            }
        }
        Err("plugin root not found (no ontology/vocab.yaml above cwd or the tfa binary); pass --root".into())
    }
}

/// The error every unfilled command returns (exit code 2): `not built yet: <name>`.
pub fn not_built<T>(name: &str) -> Res<T> {
    Err(format!("not built yet: {name}"))
}

// ---------------------------------------------------------------- C2

/// `tfa baseline` — the one start measurement: fta-prof runs the reference once under the shim.
#[derive(Args, Debug, Clone)]
pub struct BaselineArgs {
    /// reference training command, one string (shell-split), e.g. "python train.py --iters 200"
    #[arg(long)]
    pub entry: String,
    /// steps recorded as truth/RNG/spec before measuring (shim `--k`)
    #[arg(long, default_value_t = 64)]
    pub k: usize,
    /// fta-prof measurement budget in seconds (counted after truth/DONE)
    #[arg(long, default_value_t = 60.0)]
    pub budget: f64,
    /// fta-prof `--hold-budget`: max seconds for the recording phase
    #[arg(long, default_value_t = 120.0)]
    pub hold_budget: f64,
    /// env steps per training step for fta-prof (default: from spec.yaml dims after recording)
    #[arg(long)]
    pub env_per_step: Option<u64>,
    /// output directory
    #[arg(long, default_value = paths::BASELINE)]
    pub out: PathBuf,
    /// python interpreter for the shim (default: python, else python3)
    #[arg(long)]
    pub python: Option<String>,
    /// fta-prof binary (default: PATH, else <plugin>/tools/target/release/fta-prof)
    #[arg(long)]
    pub fta_prof: Option<PathBuf>,
    /// held-out seeds replayed after measuring (`heldout/`, never shown to workers)
    #[arg(long, default_value_t = 2)]
    pub heldout_seeds: u32,
    /// precision of the low-precision replay (`truth_lowp/`): f32 | bf16; default one step below the reference dtype
    #[arg(long, value_parser = ["f32", "bf16", "f16"])]
    pub lowp: Option<String>,
}

/// `tfa sol` — speed-of-light bound per step and per env step.
#[derive(Args, Debug, Clone)]
pub struct SolArgs {
    #[arg(long, default_value = paths::SPEC)]
    pub spec: PathBuf,
    /// contract for per-kernel bounds (default: native/contract.yaml when it exists)
    #[arg(long)]
    pub contract: Option<PathBuf>,
    /// `auto` (detect) or a GPU name from the peak table, e.g. "RTX 5070 Ti"
    #[arg(long, default_value = "auto")]
    pub gpu: String,
    /// baseline speed for the "max speedup" figure
    #[arg(long, default_value = paths::SPEED)]
    pub speed: PathBuf,
    #[arg(long, default_value = paths::SOL)]
    pub out: PathBuf,
}

/// `tfa spec ask "<question>"` — a module agent (which never sees the reference) asks for a spec
/// detail; the question is appended to `.tfa/baseline/questions.jsonl` and answered by the analysis
/// role (the only one that reads the reference) as a new spec.yaml entry, never as code.
#[derive(Args, Debug, Clone)]
pub struct SpecAskArgs {
    pub question: String,
    /// asking module
    #[arg(long)]
    pub module: Option<String>,
    /// wait for the answer up to this many seconds (0 = return at once with the question id)
    #[arg(long, default_value_t = 0.0)]
    pub wait: f64,
    #[arg(long, default_value = paths::SPEC)]
    pub spec: PathBuf,
    #[arg(long, default_value = paths::QUESTIONS)]
    pub questions: PathBuf,
}

// ---------------------------------------------------------------- D1 / D2

/// `tfa contract check [<contract>]`
#[derive(Args, Debug, Clone)]
pub struct ContractCheckArgs {
    #[arg(default_value = paths::CONTRACT)]
    pub contract: PathBuf,
    /// ontology index for technique ids (default: <plugin>/ontology/index.json)
    #[arg(long)]
    pub index: Option<PathBuf>,
}

/// `tfa native new`
#[derive(Args, Debug, Clone)]
pub struct NativeNewArgs {
    #[arg(long, default_value = paths::SPEC)]
    pub spec: PathBuf,
    #[arg(long, default_value = paths::CONTRACT)]
    pub contract: PathBuf,
    #[arg(long, default_value = paths::NATIVE)]
    pub out: PathBuf,
    /// overwrite generated (non-slot) files that already exist
    #[arg(long)]
    pub force: bool,
    /// also prepare one git worktree per module with slots under .tfa/wt/<module> (native/ only, no reference)
    #[arg(long)]
    pub worktrees: bool,
}

// ---------------------------------------------------------------- E2 / E3 / E4 / E5

/// `tfa card coverage --placement` (the plain `tfa card coverage` stays in cards.rs)
#[derive(Args, Debug, Clone)]
pub struct CardCoverageArgs {
    /// placement dir (default <plugin>/ontology/cards/placement)
    #[arg(long)]
    pub placement_dir: Option<PathBuf>,
    /// parts dir for `embeds` cross-check (default <plugin>/native/fta-core/parts)
    #[arg(long)]
    pub parts_dir: Option<PathBuf>,
}

/// `tfa hook pre-tool-use|stop` — called by hooks/hooks.json with the hook JSON on stdin.
#[derive(Args, Debug, Clone)]
pub struct HookArgs {
    #[arg(value_parser = ["pre-tool-use", "stop"])]
    pub event: String,
}

/// `tfa card audit`
#[derive(Args, Debug, Clone)]
pub struct CardAuditArgs {
    /// fta-prof output dir of the end measurement
    #[arg(long, default_value = paths::FINAL_PROF)]
    pub prof: PathBuf,
    #[arg(long, default_value = paths::CONTRACT)]
    pub contract: PathBuf,
    /// placement dir for the repair menus (default <plugin>/ontology/cards/placement)
    #[arg(long)]
    pub placement_dir: Option<PathBuf>,
    /// findings below this severity (fraction of step time) are ignored
    #[arg(long, default_value_t = 0.02)]
    pub min_severity: f64,
    #[arg(long, default_value = paths::AUDIT)]
    pub out: PathBuf,
}

/// `tfa native lint` (`--dir`, not `--root`: `--root` is the global plugin-root flag)
#[derive(Args, Debug, Clone)]
pub struct NativeLintArgs {
    #[arg(long, default_value = paths::NATIVE)]
    pub dir: PathBuf,
    /// only report hits in these files/dirs (relative to --dir), e.g. a module agent's own files
    #[arg(long)]
    pub only: Vec<PathBuf>,
    #[arg(long, default_value = paths::LINT)]
    pub out: PathBuf,
}

// ---------------------------------------------------------------- F1 / F2 / F3

/// `tfa verify` — the only process that reads truth. `--stage` writes the inputs-only case set
/// (`verify_in/`) the native binary consumes; a plain run compares `verify_out/` with truth and
/// updates `native/status.json` (the only writer of `pass`).
#[derive(Args, Debug, Clone)]
pub struct VerifyArgs {
    /// what the native binary wrote (`verify_out/`)
    #[arg(long, default_value = paths::VERIFY_OUT)]
    pub out_dir: PathBuf,
    /// staged inputs for the native binary (`verify_in/`, no expected outputs)
    #[arg(long, default_value = paths::VERIFY_IN)]
    pub in_dir: PathBuf,
    /// only stage `--in-dir` (cases, perturbed variants, replay tensors) and exit
    #[arg(long)]
    pub stage: bool,
    /// reference at high precision (`ref_hi`)
    #[arg(long, default_value = paths::TRUTH)]
    pub truth: PathBuf,
    /// reference re-run at low precision (`ref_lowp`): limit = k·|ref_lowp − ref_hi| + atol_floor
    #[arg(long, default_value = paths::TRUTH_LOWP)]
    pub truth_lowp: PathBuf,
    /// held-out truth (other seeds); never staged into a module agent's worktree
    #[arg(long, default_value = paths::HELDOUT)]
    pub heldout: PathBuf,
    #[arg(long, default_value = paths::RNG)]
    pub rng: PathBuf,
    #[arg(long, default_value = paths::CONTRACT)]
    pub contract: PathBuf,
    #[arg(long, default_value = paths::SPEC)]
    pub spec: PathBuf,
    /// subset of L1,L2,L3
    #[arg(long, value_delimiter = ',', default_value = "L1,L2,L3")]
    pub layers: Vec<String>,
    /// only this module's L1 cases (module agents' own check)
    #[arg(long)]
    pub module: Option<String>,
    /// only this case (`<case>` or `<case>#<env>` to reproduce one env)
    #[arg(long)]
    pub case: Option<String>,
    /// deterministic per-module sample of cases (Stop-hook check); the full set is the gate
    #[arg(long)]
    pub fast: bool,
    /// modules whose slots replay recorded boundary tensors (`FTA_REPLAY_MODULES`), comma list
    #[arg(long, value_delimiter = ',')]
    pub replay: Vec<String>,
    /// run this native binary with --fta-verify first (repair/bisect); otherwise only compare
    #[arg(long)]
    pub run: Option<PathBuf>,
    /// FTA_OFF value for --run
    #[arg(long)]
    pub flags_off: Option<String>,
    #[arg(long, default_value = paths::STATUS)]
    pub status: PathBuf,
    #[arg(long, default_value = paths::VERIFY)]
    pub out: PathBuf,
}

/// `tfa bisect`
#[derive(Args, Debug, Clone)]
pub struct BisectArgs {
    #[arg(long, default_value = paths::RUN)]
    pub run: PathBuf,
    /// search over optimization flags (`FTA_OFF`): `all` or a comma list of contract flag names
    #[arg(long, conflicts_with = "modules")]
    pub flags: Option<String>,
    /// search over modules by oracle mixing (`FTA_REPLAY_MODULES`): `all` or a comma list.
    /// Neither --flags nor --modules = `--flags all`.
    #[arg(long)]
    pub modules: Option<String>,
    /// restrict to flags of these classes (perf,numerics,algorithm); used by train-eq
    #[arg(long, value_delimiter = ',')]
    pub class: Vec<String>,
    #[arg(long, value_delimiter = ',', default_value = "L1,L2,L3")]
    pub layers: Vec<String>,
    #[arg(long, default_value = paths::CONTRACT)]
    pub contract: PathBuf,
    #[arg(long, default_value = paths::BISECT)]
    pub out: PathBuf,
}

/// `tfa train-eq` (L4)
#[derive(Args, Debug, Clone)]
pub struct TrainEqArgs {
    /// native training command; `{seed}`, `{samples}`, `{log}` are substituted
    #[arg(long, default_value = "native/run --fta-train --seed {seed} --samples {samples} --log-csv {log}")]
    pub native_cmd: String,
    /// reference command (default: spec.yaml `entry` with `--seed {seed}` set); `{seed}`, `{samples}`, `{log}` substituted
    #[arg(long, conflicts_with = "reference_logs")]
    pub reference_cmd: Option<String>,
    /// existing reference logs (CSV/TensorBoard export), one file per seed
    #[arg(long)]
    pub reference_logs: Option<PathBuf>,
    #[arg(long, default_value_t = 3)]
    pub seeds: u32,
    /// metric column, e.g. episodic_return
    #[arg(long, default_value = "episodic_return")]
    pub metric: String,
    /// env samples per run (default: the reference's own run length from spec.yaml)
    #[arg(long)]
    pub samples: Option<u64>,
    /// non-inferiority margin, fraction of the reference metric
    #[arg(long, default_value_t = 0.05)]
    pub delta: f64,
    /// detach as a background job and return at once
    #[arg(long)]
    pub background: bool,
    #[arg(long, default_value = paths::SPEC)]
    pub spec: PathBuf,
    /// reference runs start only after this end-measurement summary exists
    #[arg(long, default_value = ".tfa/final/prof/summary.json")]
    pub wait_for: PathBuf,
    #[arg(long, default_value = paths::TRAIN_EQ)]
    pub out: PathBuf,
}

// ---------------------------------------------------------------- G1 / H1

/// `tfa report --native` inputs (all optional; missing inputs are reported as missing).
#[derive(Args, Debug, Clone, Default)]
pub struct NativeReportArgs {
    #[arg(long, default_value = paths::REPORT_MD)]
    pub out: PathBuf,
}

/// `tfa go --flow native`
#[derive(Args, Debug, Clone)]
pub struct GoNativeArgs {
    /// reference training command (default: .tfa/flow.json or the project's entry file)
    #[arg(long)]
    pub entry: Option<String>,
    /// CPU path: no fta-prof GPU collectors, no CUDA build (FTA_DEVICE=cpu)
    #[arg(long)]
    pub cpu: bool,
    /// `claude` or `stub:<dir>` (copy agent results from <dir>, for flow tests)
    #[arg(long, default_value = "claude")]
    pub agents: String,
    #[arg(long, default_value_t = 10)]
    pub max_parallel: usize,
    /// opt-in correctness repair rounds for verify failures. 0 (default) = design once: agents write
    /// the code once without building, testing or measuring; the harness builds (one compile-fix pass
    /// on errors), verifies and measures once at the end and reports
    #[arg(long, default_value_t = 0)]
    pub max_repairs: usize,
    /// speed repair rounds after a verified, measured build (audit/gap items). 0 = build the planner's
    /// design once: repair only verify failures, measure once at the end for the report
    #[arg(long, default_value_t = 0)]
    pub speed_repairs: usize,
}

// ---------------------------------------------------------------- H3

/// `tfa eval run|report`
#[derive(Args, Debug, Clone)]
pub struct EvalArgs {
    #[arg(value_parser = ["run", "report"])]
    pub action: String,
    #[arg(long, default_value = paths::EVAL_PROJECTS)]
    pub projects: PathBuf,
    /// `claude` or `stub:<dir>`
    #[arg(long, default_value = "claude")]
    pub agents: String,
    #[arg(long, default_value = paths::EVAL_RESULTS)]
    pub results: PathBuf,
}
