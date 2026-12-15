use crate::util::Res;
use clap::Args;
use std::path::{Path, PathBuf};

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
    pub const SPEC_DOC: &str = "SPEC.md";
    pub const SPEC_STEPS: &str = "spec/steps";
    pub const ORACLE: &str = ".tfa/baseline/oracle.json";
    pub const VERIFY_IN: &str = "verify_in";
    pub const VERIFY_OUT: &str = "verify_out";
    pub const STATUS: &str = "native/status.json";
    pub const VERIFY: &str = ".tfa/verify.json";
    pub const BISECT: &str = ".tfa/bisect.json";
    pub const AUDIT: &str = ".tfa/audit.json";
    pub const LINT: &str = ".tfa/lint.json";
    pub const TRAIN_EQ: &str = ".tfa/train_eq.json";
    pub const FLOW: &str = ".tfa/flow.json";
    pub const GPU_LOCK: &str = ".tfa/gpu-lock";
    pub const REPORT_MD: &str = ".tfa/REPORT.md";
    pub const REPORT_JSON: &str = ".tfa/report.json";
    pub const WORKTREES: &str = ".tfa/wt";
    pub const VOCAB: &str = "ontology/cards/vocab.yaml";
    pub const PLACEMENT: &str = "ontology/cards/placement";
    pub const EVAL_PROJECTS: &str = "evals/projects";
    pub const EVAL_RESULTS: &str = "evals/results";
}

pub const MODULES: &[&str] = &["sim", "obs", "policy", "algo", "runner", "datapath", "verify"];

#[derive(Debug, Clone)]
pub struct Env {
    pub project: PathBuf,
    pub root: Option<PathBuf>,
    pub json: bool,
}

impl Env {
    pub fn path(&self, p: impl AsRef<Path>) -> PathBuf {
        let p = p.as_ref();
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.project.join(p)
        }
    }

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

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa baseline` — the one start measurement: fta-prof runs the reference once under the shim.")]
pub struct BaselineArgs {
    #[arg(help = "reference training command, one string (shell-split), e.g. \"python train.py --iters 200\"")]
    #[arg(long)]
    pub entry: String,
    #[arg(help = "steps recorded as truth/RNG/spec before measuring (shim `--k`)")]
    #[arg(long, default_value_t = 64)]
    pub k: usize,
    #[arg(help = "fta-prof measurement budget in seconds (counted after truth/DONE)")]
    #[arg(long, default_value_t = 60.0)]
    pub budget: f64,
    #[arg(help = "fta-prof `--hold-budget`: max seconds for the recording phase")]
    #[arg(long, default_value_t = 120.0)]
    pub hold_budget: f64,
    #[arg(help = "env steps per training step for fta-prof (default: from spec.yaml dims after recording)")]
    #[arg(long)]
    pub env_per_step: Option<u64>,
    #[arg(help = "output directory")]
    #[arg(long, default_value = paths::BASELINE)]
    pub out: PathBuf,
    #[arg(help = "python interpreter for the shim (default: python, else python3)")]
    #[arg(long)]
    pub python: Option<String>,
    #[arg(help = "fta-prof binary (default: PATH, else <plugin>/tools/target/release/fta-prof)")]
    #[arg(long)]
    pub fta_prof: Option<PathBuf>,
    #[arg(help = "held-out seeds replayed after measuring (`heldout/`, never shown to workers)")]
    #[arg(long, default_value_t = 2)]
    pub heldout_seeds: u32,
    #[arg(help = "precision of the low-precision replay (`truth_lowp/`): f32 | bf16; default one step below the reference dtype")]
    #[arg(long, value_parser = ["f32", "bf16", "f16"])]
    pub lowp: Option<String>,
    #[arg(long, help = "existing program's own check command, registered as the truth source (.tfa/baseline/oracle.json) when the reference cannot be recorded or is kept in place; runs in the program directory, exit 0 = same computation")]
    pub external_oracle: Option<String>,
}

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa sol` — speed-of-light bound per step and per env step.")]
pub struct SolArgs {
    #[arg(long, default_value = paths::SPEC)]
    pub spec: PathBuf,
    #[arg(help = "contract for per-kernel bounds (default: native/contract.yaml when it exists)")]
    #[arg(long)]
    pub contract: Option<PathBuf>,
    #[arg(help = "`auto` (detect) or a GPU name from the peak table, e.g. \"RTX 5070 Ti\"")]
    #[arg(long, default_value = "auto")]
    pub gpu: String,
    #[arg(help = "baseline speed for the \"max speedup\" figure")]
    #[arg(long, default_value = paths::SPEED)]
    pub speed: PathBuf,
    #[arg(long, default_value = paths::SOL)]
    pub out: PathBuf,
}

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa spec ask \"<question>\"` — a module agent (which never sees the reference) asks for a spec detail; the question is appended to `.tfa/baseline/questions.jsonl` and answered by the analysis role (the only one that reads the reference) as a new spec.yaml entry, never as code.")]
pub struct SpecAskArgs {
    pub question: String,
    #[arg(help = "asking module")]
    #[arg(long)]
    pub module: Option<String>,
    #[arg(help = "wait for the answer up to this many seconds (0 = return at once with the question id)")]
    #[arg(long, default_value_t = 0.0)]
    pub wait: f64,
    #[arg(long, default_value = paths::SPEC)]
    pub spec: PathBuf,
    #[arg(long, default_value = paths::QUESTIONS)]
    pub questions: PathBuf,
}

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa contract check [<contract>]`")]
pub struct ContractCheckArgs {
    #[arg(default_value = paths::CONTRACT)]
    pub contract: PathBuf,
    #[arg(help = "ontology index for technique ids (default: <plugin>/ontology/index.json)")]
    #[arg(long)]
    pub index: Option<PathBuf>,
}

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa native structure`")]
pub struct NativeStructureArgs {
    #[arg(help = "gap file of an end measurement")]
    #[arg(long, default_value = ".tfa/gap.json")]
    pub gap: PathBuf,
    #[arg(help = "recompute from this end-measurement profile directory (e.g. .tfa/final/prof) into .tfa/structure_gap.json, keeping the gap file's step time")]
    #[arg(long)]
    pub prof: Option<PathBuf>,
}

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa native resources`")]
pub struct NativeResourcesArgs {
    #[arg(help = "parse this saved `nvcc -Xptxas -v` output instead of compiling native/**/*.cu")]
    #[arg(long)]
    pub log: Option<PathBuf>,
    #[arg(help = "compute capability, e.g. 89 (default: device.sm of .tfa/sol.json, else native)")]
    #[arg(long)]
    pub sm: Option<u32>,
    #[arg(help = "native tree to compile, e.g. a repair worktree (default: the project's native/); with --dir the result is printed, not written")]
    #[arg(long)]
    pub dir: Option<PathBuf>,
}

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa native new`")]
pub struct NativeNewArgs {
    #[arg(long, default_value = paths::SPEC)]
    pub spec: PathBuf,
    #[arg(long, default_value = paths::CONTRACT)]
    pub contract: PathBuf,
    #[arg(long, default_value = paths::NATIVE)]
    pub out: PathBuf,
    #[arg(help = "overwrite generated (non-slot) files that already exist")]
    #[arg(long)]
    pub force: bool,
    #[arg(help = "also prepare one git worktree per module with slots under .tfa/wt/<module> (native/ only, no reference)")]
    #[arg(long)]
    pub worktrees: bool,
}

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa hook pre-tool-use|stop` — called by hooks/hooks.json with the hook JSON on stdin.")]
pub struct HookArgs {
    #[arg(value_parser = ["pre-tool-use", "stop"])]
    pub event: String,
}

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa card audit`")]
pub struct CardAuditArgs {
    #[arg(help = "fta-prof output dir of the end measurement")]
    #[arg(long, default_value = paths::FINAL_PROF)]
    pub prof: PathBuf,
    #[arg(long, default_value = paths::CONTRACT)]
    pub contract: PathBuf,
    #[arg(help = "placement dir for the repair menus (default <plugin>/ontology/cards/placement)")]
    #[arg(long)]
    pub placement_dir: Option<PathBuf>,
    #[arg(help = "findings below this severity (fraction of step time) are ignored")]
    #[arg(long, default_value_t = 0.02)]
    pub min_severity: f64,
    #[arg(long, default_value = paths::AUDIT)]
    pub out: PathBuf,
}

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa native lint` (`--dir`, not `--root`: `--root` is the global plugin-root flag)")]
pub struct NativeLintArgs {
    #[arg(long, default_value = paths::NATIVE)]
    pub dir: PathBuf,
    #[arg(help = "only report hits in these files/dirs (relative to --dir), e.g. a module agent's own files")]
    #[arg(long)]
    pub only: Vec<PathBuf>,
    #[arg(long, default_value = paths::LINT)]
    pub out: PathBuf,
}

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa verify` — the only process that reads truth. `--stage` writes the inputs-only case set (`verify_in/`) the native binary consumes; a plain run compares `verify_out/` with truth and updates `native/status.json` (the only writer of `pass`).")]
pub struct VerifyArgs {
    #[arg(help = "what the native binary wrote (`verify_out/`)")]
    #[arg(long, default_value = paths::VERIFY_OUT)]
    pub out_dir: PathBuf,
    #[arg(help = "staged inputs for the native binary (`verify_in/`, no expected outputs)")]
    #[arg(long, default_value = paths::VERIFY_IN)]
    pub in_dir: PathBuf,
    #[arg(help = "only stage `--in-dir` (cases, perturbed variants, replay tensors) and exit")]
    #[arg(long)]
    pub stage: bool,
    #[arg(help = "reference at high precision (`ref_hi`)")]
    #[arg(long, default_value = paths::TRUTH)]
    pub truth: PathBuf,
    #[arg(help = "reference re-run at low precision (`ref_lowp`): limit = k·|ref_lowp − ref_hi| + atol_floor")]
    #[arg(long, default_value = paths::TRUTH_LOWP)]
    pub truth_lowp: PathBuf,
    #[arg(help = "held-out truth (other seeds); never staged into a module agent's worktree")]
    #[arg(long, default_value = paths::HELDOUT)]
    pub heldout: PathBuf,
    #[arg(long, default_value = paths::RNG)]
    pub rng: PathBuf,
    #[arg(long, default_value = paths::CONTRACT)]
    pub contract: PathBuf,
    #[arg(long, default_value = paths::SPEC)]
    pub spec: PathBuf,
    #[arg(help = "subset of L1,L2,L3")]
    #[arg(long, value_delimiter = ',', default_value = "L1,L2,L3")]
    pub layers: Vec<String>,
    #[arg(help = "only this module's L1 cases (module agents' own check)")]
    #[arg(long)]
    pub module: Option<String>,
    #[arg(help = "only this case (`<case>` or `<case>#<env>` to reproduce one env)")]
    #[arg(long)]
    pub case: Option<String>,
    #[arg(help = "deterministic per-module sample of cases (Stop-hook check); the full set is the gate")]
    #[arg(long)]
    pub fast: bool,
    #[arg(help = "modules whose slots replay recorded boundary tensors (`FTA_REPLAY_MODULES`), comma list")]
    #[arg(long, value_delimiter = ',')]
    pub replay: Vec<String>,
    #[arg(help = "run this native binary with --fta-verify first (repair/bisect); otherwise only compare")]
    #[arg(long)]
    pub run: Option<PathBuf>,
    #[arg(help = "FTA_OFF value for --run")]
    #[arg(long)]
    pub flags_off: Option<String>,
    #[arg(long, default_value = paths::STATUS)]
    pub status: PathBuf,
    #[arg(long, default_value = paths::VERIFY)]
    pub out: PathBuf,
    #[arg(help = "run the L1/L2 cases twice and with a second launch shape (FTA_BLOCK_ALT=1); require bitwise-equal outputs")]
    #[arg(long)]
    pub determinism: bool,
}

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa bisect`")]
pub struct BisectArgs {
    #[arg(long, default_value = paths::RUN)]
    pub run: PathBuf,
    #[arg(help = "search over optimization flags (`FTA_OFF`): `all` or a comma list of contract flag names")]
    #[arg(long, conflicts_with = "modules")]
    pub flags: Option<String>,
    #[arg(help = "search over modules by oracle mixing (`FTA_REPLAY_MODULES`): `all` or a comma list. Neither --flags nor --modules = `--flags all`.")]
    #[arg(long)]
    pub modules: Option<String>,
    #[arg(help = "restrict to flags of these classes (perf,numerics,algorithm); used by train-eq")]
    #[arg(long, value_delimiter = ',')]
    pub class: Vec<String>,
    #[arg(long, value_delimiter = ',', default_value = "L1,L2,L3")]
    pub layers: Vec<String>,
    #[arg(long, default_value = paths::CONTRACT)]
    pub contract: PathBuf,
    #[arg(long, default_value = paths::BISECT)]
    pub out: PathBuf,
}

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa train-eq` (L4)")]
pub struct TrainEqArgs {
    #[arg(help = "native training command; `{seed}`, `{steps}` (samples / env_per_step), `{log}` are substituted")]
    #[arg(long, default_value = "native/run --fta-train --seed {seed} --steps {steps} --log-csv {log}")]
    pub native_cmd: String,
    #[arg(help = "reference command (default: spec.yaml `entry` with `--seed {seed}` set); `{seed}`, `{samples}`, `{log}` substituted")]
    #[arg(long, conflicts_with = "reference_logs")]
    pub reference_cmd: Option<String>,
    #[arg(help = "existing reference logs (CSV/TensorBoard export), one file per seed")]
    #[arg(long)]
    pub reference_logs: Option<PathBuf>,
    #[arg(long, default_value_t = 3)]
    pub seeds: u32,
    #[arg(help = "metric column, e.g. episodic_return")]
    #[arg(long, default_value = "episodic_return")]
    pub metric: String,
    #[arg(help = "env samples per run (default: the reference's own run length from spec.yaml)")]
    #[arg(long)]
    pub samples: Option<u64>,
    #[arg(help = "non-inferiority margin, fraction of the reference metric")]
    #[arg(long, default_value_t = 0.05)]
    pub delta: f64,
    #[arg(help = "detach as a background job and return at once")]
    #[arg(long)]
    pub background: bool,
    #[arg(long, default_value = paths::SPEC)]
    pub spec: PathBuf,
    #[arg(help = "reference runs start only after this end-measurement summary exists")]
    #[arg(long, default_value = ".tfa/final/prof/summary.json")]
    pub wait_for: PathBuf,
    #[arg(long, default_value = paths::TRAIN_EQ)]
    pub out: PathBuf,
}

#[derive(Args, Debug, Clone, Default)]
#[command(about = "`tfa report` inputs (all optional; missing inputs are reported as missing).")]
pub struct NativeReportArgs {
    #[arg(long, default_value = paths::REPORT_MD)]
    pub out: PathBuf,
    #[arg(long, help = "open .tfa/final/report.html in the browser")]
    pub open: bool,
}

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa go`")]
pub struct GoNativeArgs {
    #[arg(help = "reference training command (default: .tfa/flow.json or the project's entry file)")]
    #[arg(long)]
    pub entry: Option<String>,
    #[arg(help = "CPU path: no fta-prof GPU collectors, no CUDA build (FTA_DEVICE=cpu)")]
    #[arg(long)]
    pub cpu: bool,
    #[arg(help = "`claude` or `stub:<dir>` (copy agent results from <dir>, for flow tests)")]
    #[arg(long, default_value = "claude")]
    pub agents: String,
    #[arg(long, default_value_t = 10)]
    pub max_parallel: usize,
    #[arg(help = "correctness repair rounds for build and verify failures, counted apart from --speed-repairs")]
    #[arg(long, default_value_t = 3)]
    pub max_repairs: usize,
    #[arg(help = "cap on speed repair rounds after a verified, measured build, counted apart from --max-repairs; without it the loop runs until 3 rounds in a row bring no new best build or the judge stops. 0 = measure once for the report")]
    #[arg(long)]
    pub speed_repairs: Option<usize>,
    #[arg(long, help = "command that exits 0 when the program computes the same result as the reference (passed to `tfa baseline --external-oracle`)")]
    pub external_oracle: Option<String>,
}

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa eval report`")]
pub struct EvalArgs {
    #[arg(value_parser = ["report"])]
    pub action: String,
    #[arg(long, default_value = paths::EVAL_RESULTS)]
    pub results: PathBuf,
}
