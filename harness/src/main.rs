use tfa::native_cli::{self, Env};
use tfa::{agent, agent_native, aggregate, baseline, bisect, calib, judge, card_audit, card_coverage, cards, contract_check, eval, glossary, hook, jobs, mcp, model, native_lint, native_new, native_report, ptxas, selftest, sol, spec_ask, spec_check, tools, train_eq, util::Outcome, validate, verify};

use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "fast-train-anything harness (tfa)")]
#[command(name = "tfa", version, about)]
struct Cli {
    #[arg(help = "ontology root (default: nearest parent containing ontology/vocab.yaml)")]
    #[arg(long, global = true)]
    root: Option<PathBuf>,
    #[arg(help = "project directory holding .tfa/ (default: current directory)")]
    #[arg(long, global = true)]
    project: Option<PathBuf>,
    #[arg(help = "print machine-readable JSON instead of text")]
    #[arg(long, global = true)]
    json: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    #[command(about = "check every ontology/repos/*.yaml against SCHEMA + vocab, and coverage of work/all_repos.txt")]
    Validate {
        #[arg(long)]
        strict: bool,
    },
    #[command(about = "aggregate records into ontology/techniques/, ontology/index.json and docs/*.md")]
    Build,
    #[command(about = "confirm every evidence path exists at the recorded commit (uses `gh api`, cached)")]
    CheckEvidence {
        #[arg(long)]
        repo: Option<String>,
        #[arg(long, default_value_t = 8)]
        jobs: usize,
    },
    #[command(about = "stdio MCP server listing the core tools of one role (tool_registry.yaml)")]
    Mcp {
        #[arg(long, default_value = "planner", value_parser = ["planner", "worker", "repair", "spec"])]
        role: String,
    },
    #[command(about = "check toolchain, CUDA, driver, GPU counter permission, TdrDelay, binaries, embedding model; prints fixes")]
    Doctor {
        #[arg(help = "download the embedding model if missing (needs the `hf` CLI)")]
        #[arg(long)]
        fix: bool,
    },
    #[command(about = "register the MCP server with Claude Code and Codex")]
    Setup {
        #[arg(long)]
        remove: bool,
        #[arg(long)]
        dry_run: bool,
    },
    #[command(about = "compact explanation of one technique")]
    Explain { technique: String },
    #[command(about = "plant wrong optimizations and confirm the checkers catch them")]
    Selftest {
        #[arg(long)]
        keep: bool,
    },
    #[command(about = "the native-rebuild report (.tfa/REPORT.md + report.json)")]
    Report(native_cli::NativeReportArgs),
    #[command(about = "the native rebuild on --project, no questions: doctor, baseline, sol, design, generate, parallel module agents, final measurement, verify, audit, judge, repair, train-eq, report")]
    Go(native_cli::GoNativeArgs),
    #[command(about = "cheap canned-agent and replay cases, one per CR-29 group, on a throwaway project: PASS/FAIL per case")] Preflight(tfa::preflight::PreflightArgs),
    #[command(about = "print a module card (sim|obs|policy|algo|runner|datapath|verify|v2|none), `coverage` to check every technique id is carded, or `build` to regenerate ontology/cards from the ontology; `card coverage --placement` also checks technique placement; `card audit` turns the end measurement into repair items")]
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    Card {
        #[command(subcommand)]
        action: Option<CardCmd>,
        #[arg(required = true)]
        name: Option<String>,
        #[arg(help = "with `coverage`: also check ontology/cards/placement/*.yaml")]
        #[arg(long)]
        placement: bool,
        #[arg(long, help = "print the full reference card (default: concise module briefing)")]
        all: bool,
        #[command(flatten)]
        cov: native_cli::CardCoverageArgs,
    },
    #[command(about = "one start measurement: fta-prof runs the reference once under the shim (speed, spec, truth, RNG)")]
    Baseline(native_cli::BaselineArgs),
    #[command(about = "speed-of-light bound per step / env step (.tfa/sol.json)")]
    Sol(native_cli::SolArgs),
    #[command(about = "judge decision from the end measurement (CR-4): replan, repair, return to planner, fix the cost model, diagnose or stop; writes .tfa/judge.json and appends .tfa/candidates.jsonl")]
    Judge(judge::JudgeArgs),
    #[command(about = "calibration memory per GPU and kernel class: `show`")]
    Calib {
        #[command(subcommand)]
        action: CalibCmd,
    },
    #[command(about = "computation spec: `ask` a question the analysis role answers in spec.yaml")]
    Spec {
        #[command(subcommand)]
        action: SpecCmd,
    },
    #[command(about = "design contract: `check`")]
    Contract {
        #[command(subcommand)]
        action: ContractCmd,
    },
    #[command(about = "first use in a repository: SPEC.md, spec/steps, project glossary, no-comments lint (idempotent)")]
    Bootstrap,
    #[command(about = "glossaries: check")]
    Glossary {
        #[command(subcommand)]
        action: GlossaryCmd,
    },
    #[command(about = "generated native project: `new` (skeleton from the contract), `lint`")]
    Native {
        #[command(subcommand)]
        action: NativeCmd,
    },
    #[command(about = "plugin hook entry (hooks/hooks.json): `pre-tool-use` | `stop`, hook JSON on stdin")]
    Hook(native_cli::HookArgs),
    #[command(about = "skill evaluation over reference projects: `run` | `report`")]
    Eval(native_cli::EvalArgs),
    #[command(about = "L1-L3 verification of the native build against the recorded truth (the gate)")]
    Verify(native_cli::VerifyArgs),
    #[command(about = "one kernel of the native program on its recorded L1 cases: median us, GB/s, GFLOP/s, ratio to its sol bound")]
    Kbench(tfa::kbench::KbenchArgs),
    #[command(about = "isolate a verification failure: FTA_OFF flag bisection or module oracle mixing")]
    Bisect(native_cli::BisectArgs),
    #[command(about = "L4 training-outcome equivalence (background)")]
    TrainEq(native_cli::TrainEqArgs),
    #[command(about = "background jobs for long checks (L4 training-outcome runs, long benches): start / status / stop")]
    Job {
        #[command(subcommand)]
        action: JobCmd,
    },
    #[command(hide = true, name = "__job-run")]
    JobRun { name: String },
    #[command(about = "semantic + lexical ontology search (index once, search many)")]
    Onto {
        #[command(subcommand)]
        action: OntoCmd,
    },
}

#[derive(Subcommand)]
enum CalibCmd {
    #[command(about = "print calibration factors (measured / raw predicted, geometric mean) per kernel class")]
    Show {
        #[arg(long, help = "GPU name (default: .tfa/sol.json device, else every stored GPU)")]
        gpu: Option<String>,
    },
}

#[derive(Subcommand)]
enum OntoCmd {
    #[command(about = "embed every ontology chunk (techniques, evidence, placement cards) into ontology/search/embeddings.bin; only chunks whose content hash changed are re-embedded (GPU with .gpu-lock, else CPU)")]
    Index {
        #[arg(help = "EmbeddingGemma 2 directory (default $TFA_EMBED_MODEL or ~/models/embeddinggemma-2)")]
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(help = "re-embed everything")]
        #[arg(long)]
        full: bool,
    },
    #[command(about = "ranked short hits (id, summary, snippet, source) for a free-text query: exact id/path first, then EmbeddingGemma 2 dense")]
    Search {
        query: String,
        #[arg(long, default_value_t = 5)]
        k: usize,
        #[arg(help = "technique | evidence | card")]
        #[arg(long)]
        kind: Option<String>,
        #[arg(help = "auto (exact, then dense) | dense | exact")]
        #[arg(long, default_value = "auto")]
        mode: String,
        #[arg(help = "also rank placements that reject the technique (none / v2)")]
        #[arg(long)]
        include_inactive: bool,
        #[arg(help = "one row per chunk instead of one per technique")]
        #[arg(long)]
        per_chunk: bool,
    },
    #[command(about = "search quality on a labeled query set (YAML list of {q, expect: [technique ids]})")]
    Eval {
        queries: PathBuf,
        #[arg(help = "also rank rejected placements (none / v2)")]
        #[arg(long)]
        include_inactive: bool,
    },
    #[command(about = "add/refresh sources in one step: fetch at a pinned commit, write an agent work packet, then (re-run without arguments) check evidence, merge, build, place, re-index and gate on validate --strict + coverage + search eval; any failure rolls the ontology back")]
    Update {
        #[arg(help = "https://github.com/<owner>/<name>[@sha] or <owner>/<name>[@sha]")]
        sources: Vec<String>,
        #[arg(help = "re-pin an existing record to its repo's HEAD (`all`: every repo record)")]
        #[arg(long)]
        refresh: Vec<String>,
        #[arg(help = "labeled queries for the search gate (default evals/onto_search/queries.yaml)")]
        #[arg(long)]
        queries: Option<PathBuf>,
        #[arg(help = "skip the search-quality gate (index is still rebuilt)")]
        #[arg(long)]
        skip_eval: bool,
    },
    #[command(about = "reconcile placements with what fta-core parts embed, owner vetoes and the cards (parts_backlog.yaml)")]
    Place {
        #[arg(help = "report only")]
        #[arg(long)]
        dry_run: bool,
    },
}

#[derive(Subcommand)]
enum CardCmd {
    #[command(about = "end-measurement findings -> repair items per module with technique menus (.tfa/audit.json)")]
    Audit(native_cli::CardAuditArgs),
}

#[derive(Subcommand)]
enum SpecCmd {
    #[command(about = "ask for a spec detail (answered as a spec.yaml entry, never as reference code)")]
    Ask(native_cli::SpecAskArgs),
    #[command(about = "run every spec/steps/ program and check that each [claim] in SPEC.md names an existing step")]
    Check {
        #[arg(long, help = "run only steps whose path contains this")]
        only: Option<String>,
    },
}

#[derive(Subcommand)]
enum ContractCmd {
    #[command(about = "check buffers, order, events, flags and module ownership of a contract")]
    Check(native_cli::ContractCheckArgs),
    #[command(about = "record a contract change you need in SPEC.md (- CR-<n> [open] ...) instead of deviating")]
    Request {
        what: String,
        #[arg(long, default_value = "")]
        why: String,
        #[arg(long)]
        module: Option<String>,
        #[arg(long)]
        kernel: Option<String>,
    },
}

#[derive(Subcommand)]
enum GlossaryCmd {
    #[command(about = "flag Avoid words (FTA GLOSSARY.md + SPEC.md ## Glossary) in the contract, SPEC.md and spec.d/")]
    Check {
        #[arg(default_value = native_cli::paths::CONTRACT)]
        contract: std::path::PathBuf,
    },
}

#[derive(Subcommand)]
enum NativeCmd {
    #[command(about = "generate native/ (skeleton with the fast structure built in) from spec + contract")]
    New(native_cli::NativeNewArgs),
    #[command(about = "reference/framework dependence check of native/")]
    Lint(native_cli::NativeLintArgs),
    #[command(about = "registers, stack, spills, smem per kernel from nvcc -Xptxas -v (.tfa/native/resources.json)")]
    Resources(native_cli::NativeResourcesArgs),
    #[command(about = "capture the step as a CUDA graph: zero host syncs/allocations inside, replay == eager")]
    GraphCheck(tfa::graphcheck::GraphCheckArgs),
    #[command(about = "peak VRAM at target env count, 128-byte alignment of buffers and SoA strides, stream overlap vs sol co_resident")]
    MemAudit(tfa::memaudit::MemAuditArgs),
}

#[derive(Subcommand)]
enum JobCmd {
    #[command(about = "start `<cmd>` detached as job <name>; returns at once (status: .tfa/jobs/<name>/status.json)")]
    Start {
        name: String,
        #[arg(help = "kill the job after this many seconds")]
        #[arg(long)]
        timeout: Option<f64>,
        #[arg(last = true, required = true)]
        cmd: Vec<String>,
    },
    #[command(about = "state (starting|running|pass|fail|timeout|stopped|lost), elapsed, exit code, result, log tail; no name = list")]
    Status { name: Option<String> },
    #[command(about = "kill the job's process tree and mark it stopped")]
    Stop { name: String },
}

static OUT_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn emit(r: Result<Outcome, String>, json: bool) -> i32 {
    match r {
        Ok(o) => {
            let s = if json { o.data.to_string() } else { o.text.trim_end().to_string() };
            OUT_BYTES.fetch_add(s.len() + 1, std::sync::atomic::Ordering::Relaxed);
            println!("{s}");
            i32::from(o.verdict == "fail")
        }
        Err(e) => {
            if json {
                println!("{}", serde_json::json!({"verdict": "fail", "error": e}));
            } else {
                eprintln!("error: {e}");
            }
            2
        }
    }
}

fn find_root(arg: &Option<PathBuf>) -> Option<PathBuf> {
    if let Some(p) = arg {
        return Some(p.clone());
    }
    let mut d = std::env::current_dir().ok()?;
    loop {
        if d.join("ontology").join("vocab.yaml").exists() {
            return Some(d);
        }
        if !d.pop() {
            return None;
        }
    }
}

fn main() {
    let t0 = std::time::Instant::now();
    let code = std::thread::Builder::new().stack_size(64 << 20).spawn(real_main).expect("spawn main thread").join().unwrap_or(101);
    log_cli(t0);
    std::process::exit(code);
}

fn log_cli(t0: std::time::Instant) {
    if std::env::var_os("TFA_USAGE_LOGGED").is_some() {
        return;
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut words = vec![];
    let mut project = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            break;
        }
        if a == "--project" || a == "--root" {
            if a == "--project" {
                project = args.get(i + 1).map(PathBuf::from);
            }
            i += 2;
            continue;
        }
        if let Some(p) = a.strip_prefix("--project=") {
            project = Some(PathBuf::from(p));
        }
        if !a.starts_with('-') {
            words.push(a);
        }
        i += 1;
    }
    let Some(e) = tfa::registry::get().for_argv(&words) else { return };
    if matches!(e.tool.as_str(), "tfa_mcp" | "tfa_hook") {
        return;
    }
    let project = project.unwrap_or_else(cwd_project);
    let role = std::env::var("FTA_ROLE").ok().filter(|r| !r.is_empty()).unwrap_or_else(|| "cli".into());
    let trigger = std::env::var("TFA_TRIGGER").ok();
    tfa::registry::log_usage(&project, &tfa::registry::Usage { role: &role, tool: &e.tool, ms: t0.elapsed().as_millis(), out_bytes: OUT_BYTES.load(std::sync::atomic::Ordering::Relaxed), trigger: trigger.as_deref(), cand_id: std::env::var("TFA_CAND_ID").ok() });
}

fn cwd_project() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_default();
    hook::outer_project(&cwd).unwrap_or(cwd)
}

fn real_main() -> i32 {
    let cli = Cli::parse();
    let project = cli.project.clone().unwrap_or_else(cwd_project);
    let project = if project.is_absolute() { project } else { std::env::current_dir().expect("cwd").join(project) };
    let j = cli.json;
    let env = Env { project: project.clone(), root: cli.root.clone(), json: j };
    match cli.cmd {
        Cmd::Validate { strict } => {
            let root = model::root_from(&cli.root);
            let r = validate::run(&root, strict, false);
            i32::from(r.errors > 0 || (strict && r.warnings > 0))
        }
        Cmd::Build => {
            let root = model::root_from(&cli.root);
            let r = validate::run(&root, false, true);
            if r.errors > 0 {
                eprintln!("note: {} schema errors — records with parse errors are skipped", r.errors);
            }
            match aggregate::run(&root) {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("build failed: {e}");
                    1
                }
            }
        }
        Cmd::CheckEvidence { repo, jobs } => {
            let root = model::root_from(&cli.root);
            match tools::check_evidence(&root, repo, jobs) {
                Ok(0) => 0,
                Ok(_) => 1,
                Err(e) => {
                    eprintln!("{e}");
                    2
                }
            }
        }
        Cmd::Mcp { role } => {
            mcp::serve(&role);
            0
        }
        Cmd::Doctor { fix } => emit(Ok(agent::doctor(&project, fix)), j),
        Cmd::Setup { remove, dry_run } => emit(agent::setup(remove, dry_run), j),
        Cmd::Onto { action } => {
            let root = match find_root(&cli.root) {
                Some(r) => r,
                None => return emit(Err("ontology not found (--root)".into()), j),
            };
            use tfa::onto_search as os;
            emit(
                match action {
                    OntoCmd::Index { model, full } => os::index(&root, model, full),
                    OntoCmd::Search { query, k, kind, mode, include_inactive, per_chunk } => {
                        let m = match mode.as_str() {
                            "auto" => Ok(os::Mode::Auto),
                            "dense" => Ok(os::Mode::Dense),
                            "exact" => Ok(os::Mode::Exact),
                            o => Err(format!("--mode {o}: expected auto | dense | exact")),
                        };
                        m.and_then(|m| os::search_opts(&root, &query, k, kind.as_deref(), m, include_inactive, per_chunk))
                    }
                    OntoCmd::Eval { queries, include_inactive } => os::eval_opts(&root, &queries, include_inactive),
                    OntoCmd::Place { dry_run } => tfa::onto_place::run(&root, !dry_run),
                    OntoCmd::Update { sources, refresh, queries, skip_eval } => tfa::onto_update::run(&root, &tfa::onto_update::Opts { sources, refresh, queries, skip_eval }),
                },
                j,
            )
        }
        Cmd::Explain { technique } => emit(find_root(&cli.root).ok_or("ontology not found (--root)".to_string()).and_then(|r| agent::explain(&r, &technique)), j),
        Cmd::Selftest { keep } => emit(selftest::run(keep), j),
        Cmd::Report(nr) => emit(native_report::run(&env, &nr), j),
        Cmd::Go(a) => emit(agent_native::run(&env, &a), j),
        Cmd::Preflight(a) => emit(tfa::preflight::run(&env, &a), j),
        Cmd::Card { action: Some(CardCmd::Audit(a)), .. } => emit(card_audit::run(&env, &a), j),
        Cmd::Card { action: None, name, placement: true, cov, .. } if name.as_deref() == Some("coverage") => emit(card_coverage::run(&env, &cov), j),
        Cmd::Card { action: None, placement: true, .. } => emit(Err("--placement goes with `tfa card coverage`".into()), j),
        Cmd::Card { action: None, name, all, .. } => emit(find_root(&cli.root).ok_or("ontology not found (--root)".to_string()).and_then(|r| cards::card_opts(&r, &name.unwrap_or_default(), all)), j),
        Cmd::Baseline(a) => emit(baseline::run(&env, &a), j),
        Cmd::Sol(a) => emit(sol::run(&env, &a), j),
        Cmd::Judge(a) => emit(judge::run(&env, &a), j),
        Cmd::Calib { action: CalibCmd::Show { gpu } } => emit(calib::show(&env, gpu.as_deref()), j),
        Cmd::Spec { action: SpecCmd::Ask(a) } => emit(spec_ask::run(&env, &a), j),
        Cmd::Spec { action: SpecCmd::Check { only } } => emit(spec_check::run(&env, only.as_deref()), j),
        Cmd::Contract { action: ContractCmd::Check(a) } => emit(contract_check::run(&env, &a), j),
        Cmd::Contract { action: ContractCmd::Request { what, why, module, kernel } } => emit(glossary::run_request(&env, &what, &why, module.as_deref(), kernel.as_deref()), j),
        Cmd::Bootstrap => emit(tfa::bootstrap::run(&env), j),
        Cmd::Glossary { action: GlossaryCmd::Check { contract } } => emit(glossary::run_check(&env, &contract), j),
        Cmd::Native { action: NativeCmd::New(a) } => emit(native_new::run(&env, &a), j),
        Cmd::Native { action: NativeCmd::Lint(a) } => emit(native_lint::run(&env, &a), j),
        Cmd::Native { action: NativeCmd::Resources(a) } => emit(ptxas::run(&env, &a), j),
        Cmd::Hook(a) => hook::run(&env, &a),
        Cmd::Eval(a) => emit(eval::run(&env, &a), j),
        Cmd::Verify(a) => emit(verify::run(&env, &a), j),
        Cmd::Kbench(a) => emit(tfa::kbench::run(&env, &a), j),
        Cmd::Native { action: NativeCmd::GraphCheck(a) } => emit(tfa::graphcheck::run(&env, &a), j),
        Cmd::Native { action: NativeCmd::MemAudit(a) } => emit(tfa::memaudit::run(&env, &a), j),
        Cmd::Bisect(a) => emit(bisect::run(&env, &a), j),
        Cmd::TrainEq(a) => emit(train_eq::run(&env, &a), j),
        Cmd::Job { action } => match action {
            JobCmd::Start { name, timeout, cmd } => emit(jobs::start(&project, &name, &cmd, timeout), j),
            JobCmd::Status { name } => emit(jobs::status(&project, name.as_deref()), j),
            JobCmd::Stop { name } => emit(jobs::stop(&project, &name), j),
        },
        Cmd::JobRun { name } => match jobs::run(&project, &name) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("{e}");
                1
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn parses(argv: &[&str]) -> Result<Cli, String> {
        Cli::try_parse_from(std::iter::once("tfa").chain(argv.iter().copied())).map_err(|e| format!("{argv:?}: {e}"))
    }

    #[test]
    fn new_subcommands_registered() {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                for argv in [
                    &["baseline", "--entry", "python train.py"][..],
                    &["sol"],
                    &["sol", "--spec", "s.yaml", "--contract", "c.yaml", "--gpu", "auto"],
                    &["spec", "ask", "what integrator?", "--module", "sim"],
                    &["contract", "check"],
                    &["contract", "check", "native/contract.yaml"],
                    &["native", "new", "--spec", "s.yaml", "--contract", "c.yaml", "--out", "native"],
                    &["native", "lint"],
                    &["native", "lint", "--dir", "native", "--only", "sim"],
                    &["native", "new", "--worktrees"],
                    &["card", "audit", "--prof", ".tfa/final/prof", "--out", ".tfa/audit.json"],
                    &["card", "coverage", "--placement"],
                    &["hook", "pre-tool-use"],
                    &["hook", "stop"],
                    &["eval", "run", "--projects", "evals/projects", "--agents", "claude"],
                    &["eval", "report"],
                    &["baseline", "--entry", "python train.py", "--heldout-seeds", "2", "--lowp", "f32"],
                    &["verify", "--case", "sim_step_t0#3", "--heldout", "h", "--status", "native/status.json"],
                    &["card", "sim"],
                    &["card", "coverage"],
                    &["card", "build"],
                    &["verify", "--layers", "L1,L2,L3"],
                    &["verify", "--stage"],
                    &["verify", "--module", "sim", "--fast"],
                    &["verify", "--replay", "sim,obs", "--run", "native/run"],
                    &["bisect", "--run", "native/run", "--flags", "all"],
                    &["bisect", "--modules", "all"],
                    &["bisect"],
                    &["train-eq", "--background"],
                    &["train-eq", "--reference-logs", "logs", "--seeds", "3", "--metric", "episodic_return", "--samples", "100000", "--delta", "0.05"],
                    &["report"],
                    &["go"],
                    &["go", "--cpu", "--agents", "stub:x", "--max-parallel", "10"],
                    &["judge", "--dry-run"],
                    &["calib", "show"],
                    &["spec", "check"],
                    &["contract", "request", "split obs", "--module", "obs"],
                    &["mcp", "--role", "spec"],
                    &["mcp"],
                ] {
                    parses(argv).unwrap();
                }
                for gone in ["profile", "plan", "query", "init", "record", "diff", "gate", "bench", "compare", "check", "enable", "disable", "shadow", "fuzz", "status", "map", "port", "rules", "log"] {
                    assert!(parses(&[gone]).is_err(), "{gone}");
                }
                assert!(parses(&["mcp", "--role", "patch"]).is_err());
                assert!(parses(&["bisect", "--flags", "all", "--modules", "all"]).is_err());
                assert!(parses(&["hook", "post"]).is_err());
                assert!(parses(&["facts"]).is_err(), "facts was removed");
                assert!(parses(&["card", "init", "sim"]).is_err(), "card init was removed");
                assert!(cards::card_opts(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap(), "check", true).is_err(), "card check was removed");
                let routed = |argv: &[&str]| -> Option<String> {
                    let cli = parses(argv).unwrap();
                    let env = Env { project: std::env::temp_dir(), root: None, json: true };
                    let r = match cli.cmd {
                        Cmd::Baseline(a) => baseline::run(&env, &a),
                        Cmd::Sol(a) => sol::run(&env, &a),
                        Cmd::Verify(a) => verify::run(&env, &a),
                        _ => return None,
                    };
                    r.err()
                };
                for (argv, name) in [(&["baseline", "--entry", "x"][..], "baseline"), (&["sol"], "sol"), (&["verify"], "verify")] {
                    if let Some(e) = routed(argv) {
                        if e.starts_with("not built yet") {
                            assert_eq!(e, format!("not built yet: {name}"));
                        }
                    }
                }
                let want = [
                    "tfa_baseline", "tfa_sol", "tfa_spec_ask", "tfa_contract_check", "tfa_native_new", "tfa_native_lint", "tfa_card_audit", "tfa_verify", "tfa_bisect", "tfa_train_eq",
                    "tfa_report", "tfa_go", "tfa_judge", "tfa_calib", "tfa_spec_check", "tfa_contract_request",
                ];
                for n in want {
                    assert!(mcp::TOOLS.iter().any(|t| t.name == n), "MCP tool {n} missing");
                }
                for t in mcp::TOOLS {
                    let mut args = serde_json::Map::new();
                    for (n, ty, _, req, _) in t.params {
                        if *req {
                            args.insert(n.to_string(), if *ty == "array" { serde_json::json!(["x"]) } else if *n == "action" { serde_json::json!("run") } else { serde_json::json!("x") });
                        }
                    }
                    let av = mcp::argv(t, &serde_json::Value::Object(args)).unwrap();
                    let refs: Vec<&str> = av.iter().map(String::as_str).collect();
                    parses(&refs).unwrap_or_else(|e| panic!("{}: {e}", t.name));
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
