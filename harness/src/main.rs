use tfa::native_cli::{self, Env};
use tfa::{agent, agent_native, aggregate, baseline, benchx, bisect, calib, judge, card_audit, card_coverage, cards, contract_check, eval, glossary, hook, jobs, mcp, model, native_lint, native_new, native_report, ptxas, selftest, sol, spec_ask, spec_check, tools, train_eq, unit, util, validate, verify};

use clap::{Parser, Subcommand};
use std::path::PathBuf;
use unit::Outcome;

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
    #[command(about = "look up techniques by bottleneck, category, id, domain or free text")]
    Query {
        #[arg(long)]
        bottleneck: Option<String>,
        #[arg(long)]
        category: Option<String>,
        #[arg(long)]
        technique: Option<String>,
        #[arg(long)]
        domain: Option<String>,
        #[arg(long)]
        text: Option<String>,
    },
    #[command(about = "confirm every evidence path exists at the recorded commit (uses `gh api`, cached)")]
    CheckEvidence {
        #[arg(long)]
        repo: Option<String>,
        #[arg(long, default_value_t = 8)]
        jobs: usize,
    },
    #[command(about = "time a command; with --baseline or --unit: A/A rotation rounds with an IQR noise band. Bounded by --budget (whole bench), warm-up discarded, auto stop at steady state.")]
    Bench {
        #[arg(long)]
        name: Option<String>,
        #[arg(help = "discarded warm-up runs (per side in A/A mode)")]
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        #[arg(help = "fixed number of timed runs (single-command mode); default: auto stop at steady state")]
        #[arg(long)]
        repeat: Option<usize>,
        #[arg(long)]
        metric_prefix: Option<String>,
        #[arg(help = "metric is lower-is-better (default higher, e.g. SPS)")]
        #[arg(long)]
        lower_is_better: bool,
        #[arg(long, default_value = "bench")]
        out_dir: PathBuf,
        #[arg(help = "baseline command (string) for A/A rotation against the command after --")]
        #[arg(long)]
        baseline: Option<String>,
        #[arg(help = "use the unit's bench section and store .tfa/units/<unit>/bench.json")]
        #[arg(long)]
        unit: Option<String>,
        #[arg(help = "fixed number of A/A rounds; default: unit.json bench.rounds, else auto stop at steady state")]
        #[arg(long)]
        rounds: Option<usize>,
        #[arg(help = "parse `TFA_MICRO k=v` breakdown lines (kernel/launch/sync/h2d/d2h ms)")]
        #[arg(long)]
        micro: bool,
        #[arg(help = "wall-clock seconds for the whole bench, warm-up included (a run still going is killed)")]
        #[arg(long, alias = "max-time", default_value_t = 60.0)]
        budget: f64,
        #[arg(help = "do not stop at steady state (run to --repeat/--rounds or the budget)")]
        #[arg(long)]
        no_steady: bool,
        #[arg(help = "steady-state CV threshold over the last 20 iterations")]
        #[arg(long, alias = "until-stable", default_value_t = 0.02)]
        cv: f64,
        #[arg(last = true)]
        cmd: Vec<String>,
    },
    #[command(about = "compare two bench JSON files (speedup, bootstrap change test, measurement warnings)")]
    Compare { a: PathBuf, b: PathBuf },
    #[command(about = "stdio MCP server exposing every command as a tfa_* tool")]
    Mcp,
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
    #[command(about = "profile a training command (cProfile for Python), rank hotspots, guess bottlenecks")]
    Profile {
        #[arg(last = true, required = true)]
        cmd: Vec<String>,
    },
    #[command(about = "bottleneck -> pillar -> ontology techniques")]
    Plan {
        #[arg(long)]
        bottleneck: Vec<String>,
        #[arg(long, default_value_t = 8)]
        limit: usize,
    },
    #[command(about = "compact explanation of one technique")]
    Explain { technique: String },
    #[command(about = "create a unit")]
    Init {
        unit: String,
        #[arg(long)]
        original: Option<String>,
        #[arg(long)]
        candidate: Option<String>,
        #[arg(long)]
        python_target: Option<String>,
        #[arg(long)]
        python_candidate: Option<String>,
        #[arg(long, default_value = "python")]
        python: String,
        #[arg(long)]
        sources: Vec<String>,
        #[arg(long)]
        candidate_sources: Vec<String>,
        #[arg(long)]
        build: Option<String>,
        #[arg(long)]
        test: Option<String>,
        #[arg(long)]
        tests: Vec<String>,
        #[arg(long)]
        pillar: Option<String>,
        #[arg(long)]
        bottleneck: Option<String>,
        #[arg(long)]
        enable_file: Option<String>,
        #[arg(long)]
        force: bool,
    },
    #[command(about = "set a stored tolerance (user decision; > 1e-3 needs --allow-large-tolerance)")]
    Tolerance {
        unit: String,
        #[arg(long)]
        dtype: String,
        #[arg(long)]
        atol: Option<f64>,
        #[arg(long)]
        rtol: Option<f64>,
        #[arg(long)]
        ulp: Option<u64>,
        #[arg(long)]
        peak: Option<bool>,
        #[arg(long)]
        allow_large_tolerance: bool,
    },
    #[command(about = "record the original's behaviour (visible + held-out cases, fingerprints)")]
    Record {
        unit: String,
        #[arg(long)]
        inputs: Option<PathBuf>,
        #[arg(long, default_value_t = 200)]
        count: usize,
        #[arg(long)]
        no_edges: bool,
        #[arg(long)]
        held_out_every: Option<usize>,
        #[arg(long, default_value_t = 20)]
        held_out_fresh: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
    },
    #[command(about = "replay visible cases through the candidate, dtype-aware comparison")]
    Diff {
        unit: String,
        #[arg(long)]
        atol: Option<f64>,
        #[arg(long)]
        rtol: Option<f64>,
        #[arg(long)]
        ulp: Option<u64>,
        #[arg(long)]
        peak: bool,
        #[arg(long, default_value_t = 5)]
        show: usize,
        #[arg(long)]
        write_known_failures: bool,
        #[arg(long)]
        prune_known_failures: bool,
    },
    #[command(about = "definition of done")]
    Gate {
        unit: String,
        #[arg(long)]
        accept_known_failures: bool,
        #[arg(long)]
        accept_missing_baseline: bool,
    },
    #[command(about = "CI: replay + bench every unit")]
    Check {
        units: Vec<String>,
        #[arg(long)]
        no_bench: bool,
        #[arg(long, default_value_t = 5.0)]
        max_slowdown: f64,
    },
    #[command(about = "swap the candidate in (marker block)")]
    Enable {
        unit: String,
        #[arg(help = "user only: skip the gate/bench requirement")]
        #[arg(long)]
        force: bool,
    },
    #[command(about = "remove the marker block")]
    Disable { unit: String },
    #[command(about = "replay shadow-sampled inputs through both sides")]
    Shadow {
        unit: String,
        #[arg(long)]
        inputs: Option<PathBuf>,
        #[arg(long, default_value_t = 1.0)]
        sample: f64,
        #[arg(long, default_value_t = 1)]
        seed: u64,
    },
    #[command(about = "differential fuzzing")]
    Fuzz {
        unit: String,
        #[arg(long, default_value_t = 200)]
        cases: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        time: Option<f64>,
        #[arg(long)]
        keep: bool,
        #[arg(long)]
        journal: bool,
    },
    #[command(about = "units overview")]
    Status,
    #[command(about = "write .tfa/MAP.md; --check fails on stale units")]
    Map {
        #[arg(long)]
        check: bool,
    },
    #[command(about = "audit log tail")]
    Log {
        #[arg(long)]
        unit: Option<String>,
        #[arg(long, default_value_t = 30)]
        n: usize,
    },
    #[command(about = ".tfa/RULES.md")]
    Rules {
        #[arg(long)]
        add: Option<String>,
    },
    #[command(about = "plant wrong optimizations and confirm the checkers catch them")]
    Selftest {
        #[arg(long)]
        keep: bool,
    },
    #[command(about = "write .tfa/REPORT.md + card.svg (units); `--native`: the native-rebuild report (.tfa/REPORT.md + report.json)")]
    Report {
        #[arg(long)]
        native: bool,
        #[command(flatten)]
        nr: native_cli::NativeReportArgs,
    },
    #[command(about = "agent loop with attempt limit (unit flow); `--flow native`: the whole native rebuild, no questions")]
    Go {
        #[arg(help = "unit (unit flow)")]
        #[arg(required_unless_present = "flow")]
        unit: Option<String>,
        #[arg(long, required_unless_present = "flow")]
        agent: Option<String>,
        #[arg(help = "`native`: run the native-rebuild flow (doctor .. report) on --project")]
        #[arg(long, value_parser = ["native"], conflicts_with_all = ["unit", "agent"])]
        flow: Option<String>,
        #[command(flatten)]
        native: native_cli::GoNativeArgs,
        #[arg(long, default_value_t = 3)]
        attempts: usize,
        #[arg(long)]
        bench: bool,
        #[arg(long)]
        enable: bool,
    },
    #[command(about = "delegate to rust-anything / fast-anything")]
    Port {
        #[arg(long)]
        backend: String,
        #[arg(last = true)]
        args: Vec<String>,
    },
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
        #[arg(long, help = "print the whole card (default: only techniques still to apply; none/v2 and part-embedded ones hidden)")]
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
    #[command(hide = true, name = "__demo")]
    Demo { variant: String },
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

fn emit(r: Result<Outcome, String>, json: bool) -> i32 {
    match r {
        Ok(o) => {
            if json {
                println!("{}", o.data);
            } else {
                println!("{}", o.text.trim_end());
            }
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
    // Windows debug builds; run everything on a thread with a larger stack.
    let code = std::thread::Builder::new().stack_size(64 << 20).spawn(real_main).expect("spawn main thread").join().unwrap_or(101);
    std::process::exit(code);
}

fn real_main() -> i32 {
    let cli = Cli::parse();
    let project = cli.project.clone().unwrap_or_else(|| std::env::current_dir().expect("cwd"));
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
        Cmd::Query { bottleneck, category, technique, domain, text } => {
            let root = model::root_from(&cli.root);
            tools::query(&root, bottleneck, category, technique, domain, text);
            0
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
        Cmd::Bench { name, warmup, repeat, metric_prefix, lower_is_better, out_dir, baseline, unit: unit_name, rounds, micro, budget, no_steady, cv, cmd } => {
            let speed = benchx::Speed { budget_s: budget, fixed: None, steady: !no_steady, cv };
            if unit_name.is_some() || baseline.is_some() {
                let r = (|| -> Result<Outcome, String> {
                    let (base, cand, mp, hib, fixed, u) = if let Some(n) = &unit_name {
                        let u = unit::load_unit(&project, n)?;
                        let b = u.bench.clone().ok_or("unit.json has no `bench` section {baseline, candidate, metric_prefix?, rounds?}")?;
                        (util::shell_split(&b.baseline), util::shell_split(&b.candidate), b.metric_prefix.clone().or(metric_prefix.clone()), b.higher_is_better.unwrap_or(!lower_is_better), rounds.or(b.rounds), Some(u))
                    } else {
                        if cmd.is_empty() {
                            return Err("give the candidate command after --".into());
                        }
                        (util::shell_split(baseline.as_deref().unwrap()), cmd.clone(), metric_prefix.clone(), !lower_is_better, rounds, None)
                    };
                    let r = benchx::ab_bench(&project, &benchx::AbOpts { baseline: base, candidate: cand, warmup, metric_prefix: mp, higher_is_better: hib, micro, speed: benchx::Speed { fixed, ..speed.clone() } })?;
                    let text = format!(
                        "{}: speedup {:.3}x, paired change median {:.2}% [IQR {:.2}..{:.2}], A/A band {:.2}..{:.2}%, bootstrap {} CI {}\nwarnings: {}",
                        r["verdict"].as_str().unwrap_or(""),
                        r["speedup"].as_f64().unwrap_or(f64::NAN),
                        r["paired_change_pct"]["median"].as_f64().unwrap_or(f64::NAN),
                        r["paired_change_pct"]["q1"].as_f64().unwrap_or(f64::NAN),
                        r["paired_change_pct"]["q3"].as_f64().unwrap_or(f64::NAN),
                        r["aa_band_pct"]["q1"].as_f64().unwrap_or(f64::NAN),
                        r["aa_band_pct"]["q3"].as_f64().unwrap_or(f64::NAN),
                        r["bootstrap"]["verdict"],
                        r["bootstrap"]["ci95_change_pct"],
                        r["warnings"]
                    ) + &format!(
                        "\nmeasured {} rounds in {:.1}s (total {:.1}s of budget {}s, warm-up {:.1}s discarded); stop: {}",
                        r["rounds_done"],
                        r["measurement"]["measure_s"].as_f64().unwrap_or(0.0),
                        r["measurement"]["total_s"].as_f64().unwrap_or(0.0),
                        budget,
                        r["measurement"]["warmup_s"].as_f64().unwrap_or(0.0),
                        r["measurement"]["stop"].as_str().unwrap_or("")
                    );
                    if let Some(u) = &u {
                        agent::save_unit_bench(&project, u, &r)?;
                        util::audit(&project, "bench", Some(&u.name), r["verdict"].as_str().unwrap_or(""), serde_json::json!({"speedup": r["speedup"]}));
                    } else {
                        let p = out_dir.join(format!("{}-{}.json", name.clone().unwrap_or("ab".into()), util::now()));
                        util::write_json(&p, &serde_json::json!({"result": r, "provenance": benchx::provenance(&project)}))?;
                    }
                    Ok(Outcome::new(if r["verdict"] == "slower" { "fail" } else { "info" }, r, text))
                })();
                emit(r, j)
            } else {
                match tools::bench(tools::BenchOpts { name: name.unwrap_or_else(|| "bench".into()), warmup, metric_prefix, out_dir, cmd, micro, speed: benchx::Speed { fixed: repeat, ..speed } }) {
                    Ok(_) => 0,
                    Err(e) => {
                        eprintln!("bench failed: {e}");
                        1
                    }
                }
            }
        }
        Cmd::Compare { a, b } => match tools::compare(&a, &b) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("{e}");
                1
            }
        },
        Cmd::Mcp => {
            mcp::serve();
            0
        }
        Cmd::Doctor { fix } => emit(Ok(agent::doctor(&project, fix)), j),
        Cmd::Setup { remove, dry_run } => emit(agent::setup(remove, dry_run), j),
        Cmd::Profile { cmd } => emit(agent::profile(&project, &cmd), j),
        Cmd::Plan { bottleneck, limit } => emit(agent::plan(find_root(&cli.root).as_deref(), &project, bottleneck, limit), j),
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
        Cmd::Init { unit: u, original, candidate, python_target, python_candidate, python, sources, candidate_sources, build, test, tests, pillar, bottleneck, enable_file, force } => emit(
            unit::init(&project, unit::InitOpts { unit: u, original, candidate, python_target, python_candidate, python, sources, candidate_sources, build, test, tests, pillar, bottleneck, enable_file, force }),
            j,
        ),
        Cmd::Tolerance { unit: u, dtype, atol, rtol, ulp, peak, allow_large_tolerance } => emit(unit::set_tolerance(&project, &u, &dtype, atol, rtol, ulp, peak, allow_large_tolerance), j),
        Cmd::Record { unit: u, inputs, count, no_edges, held_out_every, held_out_fresh, seed } => emit(unit::record(&project, unit::RecordOpts { unit: u, inputs, count, edges: !no_edges, held_out_every, held_out_fresh, seed }), j),
        Cmd::Diff { unit: u, atol, rtol, ulp, peak, show, write_known_failures, prune_known_failures } => {
            let ov = if atol.is_some() || rtol.is_some() || ulp.is_some() { Some((atol, rtol, ulp)) } else { None };
            emit(unit::diff(&project, &u, unit::DiffOpts { override_tol: ov, peak, show, write_known_failures, prune_known_failures, ..Default::default() }), j)
        }
        Cmd::Gate { unit: u, accept_known_failures, accept_missing_baseline } => emit(unit::gate(&project, &u, unit::GateOpts { accept_known_failures, accept_missing_baseline }), j),
        Cmd::Check { units, no_bench, max_slowdown } => emit(agent::check(&project, units, no_bench, max_slowdown), j),
        Cmd::Enable { unit: u, force } => emit(unit::enable(&project, &u, force), j),
        Cmd::Disable { unit: u } => emit(unit::disable(&project, &u), j),
        Cmd::Shadow { unit: u, inputs, sample, seed } => emit(unit::shadow(&project, &u, inputs, sample, seed), j),
        Cmd::Fuzz { unit: u, cases, seed, time, keep, journal } => emit(unit::fuzz(&project, &u, cases, seed, time, keep, journal), j),
        Cmd::Status => emit(Ok(unit::status(&project)), j),
        Cmd::Map { check } => emit(unit::map(&project, check), j),
        Cmd::Log { unit: u, n } => emit(Ok(unit::log(&project, u, n)), j),
        Cmd::Rules { add } => emit(unit::rules(&project, add), j),
        Cmd::Selftest { keep } => emit(selftest::run(keep), j),
        Cmd::Report { native, nr } => emit(if native { native_report::run(&env, &nr) } else { unit::report(&project) }, j),
        Cmd::Go { unit: u, agent: a, flow, native, attempts, bench, enable } => match flow {
            Some(_) => emit(agent_native::run(&env, &native), j),
            None => emit(agent::go(&project, agent::GoOpts { unit: u.unwrap_or_default(), agent: a.unwrap_or_default(), attempts, bench, enable }), j),
        },
        Cmd::Port { backend, args } => emit(agent::port(&project, &backend, &args), j),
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
        Cmd::Demo { variant } => {
            selftest::demo_server(&variant);
            0
        }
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
                    &["report", "--native"],
                    &["report"],
                    &["go", "--flow", "native", "--cpu", "--agents", "stub:x", "--max-parallel", "10"],
                    &["go", "u", "--agent", "claude"],
                ] {
                    parses(argv).unwrap();
                }
                assert!(parses(&["go"]).is_err(), "unit flow still needs unit + agent");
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
                    "tfa_baseline", "tfa_sol", "tfa_spec_ask", "tfa_contract_check", "tfa_native_new", "tfa_native_lint", "tfa_card_coverage", "tfa_card_audit", "tfa_verify", "tfa_bisect", "tfa_train_eq",
                    "tfa_report", "tfa_go_native", "tfa_eval",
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
