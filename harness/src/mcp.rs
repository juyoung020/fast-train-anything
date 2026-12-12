//! `tfa mcp`: stdio MCP server (newline-delimited JSON-RPC 2.0). Every CLI command is a `tfa_*` tool.
//! A tool call runs this same binary with `--json`, so CLI and MCP give identical results.
//! Results: structuredContent (+ verdict), isError on fail, 32 KB delivery budget with `tfa_result` paging.
use crate::util::*;
use serde_json::{json, Value as J};
use std::io::{BufRead, Write};
use std::path::Path;

pub const BUDGET: usize = 32 * 1024;
const PROTOCOL: &str = "2025-06-18";

/// (name, subcommand words, description, read_only, destructive, params)
/// param: (name, type, description, required, positional)
type P = (&'static str, &'static str, &'static str, bool, bool);
pub struct Tool {
    pub name: &'static str,
    pub sub: &'static [&'static str],
    pub desc: &'static str,
    pub read_only: bool,
    pub destructive: bool,
    pub params: &'static [P],
}

const UNIT: P = ("unit", "string", "unit name (.tfa/units/<unit>)", true, true);

pub const TOOLS: &[Tool] = &[
    Tool { name: "tfa_doctor", sub: &["doctor"], desc: "Check toolchain (cargo, python, numpy, torch, nvcc, CUDA_PATH, nsys, ncu, driver), GPU counter permission, TdrDelay, fta-prof + injection libraries, the embedding model, MCP registration and whether another job holds the GPU; each failed check carries its fix.", read_only: true, destructive: false, params: &[] },
    Tool { name: "tfa_profile", sub: &["profile"], desc: "Run the training command under a profiler (cProfile for Python), rank hotspots by self time, 2% threshold, bottleneck guess per hotspot. Writes .tfa/profile.json.", read_only: false, destructive: false, params: &[("command", "array", "command and args, e.g. [\"python\",\"train.py\",\"--iters\",\"50\"]", true, false)] },
    Tool { name: "tfa_plan", sub: &["plan"], desc: "Bottleneck -> pillar (sim/train/gpu/prepost/base) -> ranked ontology techniques. Uses .tfa/profile.json when no bottleneck is given.", read_only: true, destructive: false, params: &[("bottleneck", "array", "bottleneck ids from ontology/vocab.yaml", false, false), ("limit", "integer", "techniques per bottleneck", false, false)] },
    Tool { name: "tfa_query", sub: &["query"], desc: "Look up ontology techniques by bottleneck, category, technique id, domain or text.", read_only: true, destructive: false, params: &[("bottleneck", "string", "", false, false), ("category", "string", "", false, false), ("technique", "string", "", false, false), ("domain", "string", "", false, false), ("text", "string", "", false, false)] },
    Tool { name: "tfa_onto_search", sub: &["onto", "search"], desc: "Semantic search over the technique ontology and its commit-pinned evidence code (exact technique id / repo / path matches first, then EmbeddingGemma 2 dense; if the model or index is missing, exact matches only plus a note to run `tfa onto index`). Returns a few short ranked hits, one per technique (its best chunk, `more` = further matches): id, kind, technique, one-line summary, snippet, source path/commit. Placements that reject a technique (none/v2) are hidden unless include_inactive=true. Use this instead of reading ontology pages or repos; then tfa_explain one id if needed.", read_only: true, destructive: false, params: &[("query", "string", "what you are looking for, any language, e.g. \"overlap H2D copies with compute\" or a technique id", true, true), ("k", "integer", "hits (default 5)", false, false), ("kind", "string", "technique | evidence | card (default all)", false, false), ("include_inactive", "boolean", "also show none/v2 placements", false, false)] },
    Tool { name: "tfa_explain", sub: &["explain"], desc: "Compact (<4 KB) explanation of one technique: effect, training use, pitfalls, evidence links.", read_only: true, destructive: false, params: &[("technique", "string", "technique id", true, true)] },
    Tool { name: "tfa_card", sub: &["card"], desc: "Print one native-rebuild module card (sim|obs|policy|algo|runner|datapath|verify|v2|none): every ontology technique assigned to that module, grouped by sub-topic, strongest evidence first.", read_only: true, destructive: false, params: &[("module", "string", "sim|obs|policy|algo|runner|datapath|verify|v2|none", true, true)] },
    Tool { name: "tfa_card_coverage", sub: &["card", "coverage"], desc: "Fail if any technique id is missing from ontology/cards/card_map.yaml, unknown, or absent from a card it lists; prints counts per bucket. placement=true also checks ontology/cards/placement/*.yaml: every v1 card id placed (part/generator/slot/repair/v2/none), names in vocab.yaml, part placements in the part's embeds.", read_only: true, destructive: false, params: &[("placement", "boolean", "also check technique placement", false, false)] },
    Tool { name: "tfa_init", sub: &["init"], desc: "Create a unit: original + candidate commands speaking the JSONL protocol (or --python-target/--python-candidate module:function to use the shim), source lists.", read_only: false, destructive: false, params: &[UNIT, ("original", "string", "command for the original", false, false), ("candidate", "string", "command for the optimized version", false, false), ("python_target", "string", "module:function of the original (Python)", false, false), ("python_candidate", "string", "module:function of the candidate (Python)", false, false), ("sources", "array", "original source files", false, false), ("candidate_sources", "array", "files the agent edits", false, false), ("tests", "array", "test files whose count may not drop", false, false), ("build", "string", "build command", false, false), ("test", "string", "test command", false, false), ("pillar", "string", "sim|train|gpu|prepost|base", false, false), ("enable_file", "string", "file that receives the enable block", false, false), ("force", "boolean", "overwrite unit.json", false, false)] },
    Tool { name: "tfa_record", sub: &["record"], desc: "Run the ORIGINAL on sampled real inputs + edge cases (NaN, inf, -0, denormal, max, empty, 4x batch) + fresh-seed inputs; store visible cases, hidden held-out cases (every 5th + fresh) and fingerprints.", read_only: false, destructive: false, params: &[UNIT, ("inputs", "string", "inputs.jsonl path (default .tfa/units/<unit>/inputs.jsonl)", false, false), ("count", "integer", "max sampled inputs (default 200)", false, false), ("held_out_fresh", "integer", "fresh-seed held-out inputs", false, false), ("seed", "integer", "", false, false)] },
    Tool { name: "tfa_diff", sub: &["diff"], desc: "Replay visible cases through the candidate and compare with dtype-aware numeric equivalence (f64 1e-12, f32 1e-6/4 ULP, bf16/f16 1e-2; ints/shapes/dtypes exact). Groups mismatches with cause hints, ratchet files, stall detection.", read_only: false, destructive: false, params: &[UNIT, ("show", "integer", "failures to show", false, false), ("peak", "boolean", "peak-relative scale (reported as loosened)", false, false)] },
    Tool { name: "tfa_gate", sub: &["gate"], desc: "Definition of done: tolerance policy, original unchanged, recordings untouched, build, tests, tests not reduced, no hardcoded recordings, no calls to the original, no stubs, visible + held-out cases match, budget. Never loosen a verdict; accept_* flags are user decisions.", read_only: false, destructive: false, params: &[UNIT, ("accept_known_failures", "boolean", "USER ONLY", false, false), ("accept_missing_baseline", "boolean", "USER ONLY", false, false)] },
    Tool { name: "tfa_bench", sub: &["bench"], desc: "A/A rotation benchmark of a unit (unit.json bench section): rounds of [baseline, baseline, candidate] rotated, IQR noise band, paired-change verdict faster/slower/noise, bootstrap CI, Tukey outliers, CPU time, provenance. Bounded by `budget` seconds (default 60, warm-up included; a run still going is killed), warm-up discarded, auto stop when every side is steady (CV < 2% over the last 20 rounds, or 95% CI half-width <= 2% after 100). Reports measurement time and stop reason. Use background=true for long benches.", read_only: false, destructive: false, params: &[("unit", "string", "unit with a bench section", true, false), ("rounds", "integer", "fixed round count (default: unit.json rounds, else auto stop)", false, false), ("budget", "number", "wall-clock seconds for the whole bench (default 60)", false, false), ("no_steady", "boolean", "do not stop at steady state", false, false), ("micro", "boolean", "parse TFA_MICRO breakdown lines", false, false)] },
    Tool { name: "tfa_compare", sub: &["compare"], desc: "Compare two bench JSON files: speedup, bootstrap change test (1% noise), measurement warnings.", read_only: true, destructive: false, params: &[("a", "string", "", true, true), ("b", "string", "", true, true)] },
    Tool { name: "tfa_check", sub: &["check"], desc: "CI: replay all units (visible + held-out) and bench them: pass / output_mismatch / regression / inconclusive.", read_only: false, destructive: false, params: &[("no_bench", "boolean", "", false, false), ("max_slowdown", "number", "% allowed slowdown", false, false)] },
    Tool { name: "tfa_enable", sub: &["enable"], desc: "Append the marker block that swaps in the candidate (refuses unless the current candidate passed gate and is not slower). TFA_MODE=old switches back at runtime.", read_only: false, destructive: true, params: &[UNIT] },
    Tool { name: "tfa_disable", sub: &["disable"], desc: "Remove the marker block; byte-exact restore when the file was not edited since.", read_only: false, destructive: true, params: &[UNIT] },
    Tool { name: "tfa_shadow", sub: &["shadow"], desc: "Replay inputs sampled during a TFA_MODE=shadow training run through original and candidate; journal mismatches.", read_only: false, destructive: false, params: &[UNIT, ("sample", "number", "fraction 0..1", false, false)] },
    Tool { name: "tfa_fuzz", sub: &["fuzz"], desc: "Differential fuzzing from recorded inputs with a seed (NaN/inf/denormal injection). keep adds failures as cases.", read_only: false, destructive: false, params: &[UNIT, ("cases", "integer", "", false, false), ("seed", "integer", "", false, false), ("time", "number", "seconds", false, false), ("keep", "boolean", "", false, false), ("journal", "boolean", "seed from shadow journal", false, false)] },
    Tool { name: "tfa_report", sub: &["report"], desc: "Write .tfa/REPORT.md and card.svg from stored gate/bench results (only numbers from those runs). native=true: the native-rebuild report (.tfa/REPORT.md + report.json): start vs end env-steps/s, % of speed-of-light, per-kernel SOL table, measurement confidence, L1-L3 and L4 status, audit/lint results, flags left off, build and run instructions.", read_only: false, destructive: false, params: &[("native", "boolean", "native-rebuild report", false, false)] },
    Tool { name: "tfa_status", sub: &["status"], desc: "Units with cases, last diff, gate (and whether it is current), bench, enabled, stale, stalled.", read_only: true, destructive: false, params: &[] },
    Tool { name: "tfa_map", sub: &["map"], desc: "Write .tfa/MAP.md; check=true fails if any original changed after recording.", read_only: false, destructive: false, params: &[("check", "boolean", "", false, false)] },
    Tool { name: "tfa_rules", sub: &["rules"], desc: "Read .tfa/RULES.md (user corrections; read before working). add appends a rule — only when the user corrects you.", read_only: false, destructive: false, params: &[("add", "string", "rule text", false, false)] },
    Tool { name: "tfa_log", sub: &["log"], desc: "Tail of .tfa/audit.jsonl.", read_only: true, destructive: false, params: &[("unit", "string", "", false, false), ("n", "integer", "", false, false)] },
    Tool { name: "tfa_selftest", sub: &["selftest"], desc: "Plant wrong optimizations (constant output, lookup table, NaN swallow, 1e-3 error, wrong dtype/shape/index/seed, swallowed exception, stale original, edited recordings, removed tests, unsynced timing, warm-up in timing, noise as speedup) and confirm the checkers catch them.", read_only: true, destructive: false, params: &[] },
    Tool { name: "tfa_go", sub: &["go"], desc: "Agent loop: TASK.md -> agent -> diff -> gate -> (bench) -> (enable), with an attempt limit and stall stop.", read_only: false, destructive: false, params: &[UNIT, ("agent", "string", "claude | codex | <command>", true, false), ("attempts", "integer", "", false, false), ("bench", "boolean", "", false, false), ("enable", "boolean", "", false, false)] },
    Tool { name: "tfa_job_start", sub: &["job", "start"], desc: "Start a long check (L4 training-outcome run, long training/eval command) as a detached background job and return at once. Status goes to .tfa/jobs/<name>/status.json, output to output.log. Poll with tfa_job_status; never wait on it.", read_only: false, destructive: false, params: &[("name", "string", "job name (letters, digits, - _ .), e.g. l4", true, true), ("command", "array", "command and args", true, false), ("timeout", "number", "kill after this many seconds", false, false)] },
    Tool { name: "tfa_job_status", sub: &["job", "status"], desc: "Poll a background job: state starting|running|pass|fail|timeout|stopped|lost, elapsed seconds, exit code, JSON result of a tfa job, last 15 log lines. No name = list all jobs. Returns immediately.", read_only: true, destructive: false, params: &[("name", "string", "job name (omit to list)", false, true)] },
    Tool { name: "tfa_job_stop", sub: &["job", "stop"], desc: "Kill a background job's process tree and mark it stopped.", read_only: false, destructive: true, params: &[("name", "string", "job name", true, true)] },
    Tool { name: "tfa_card_build", sub: &["card", "build"], desc: "Regenerate ontology/cards (card_map.yaml + 9 cards) from TECHNIQUES.md, index.json and repos/*.yaml; deterministic. Run tfa_card_coverage after.", read_only: false, destructive: false, params: &[] },
    Tool { name: "tfa_port", sub: &["port"], desc: "Delegate a plain CPU Rust port to rust-anything or fast-anything (if installed); result is stored and audited.", read_only: false, destructive: false, params: &[("backend", "string", "rust-anything | fast-anything", true, false), ("args", "array", "arguments for the backend CLI", true, false)] },
    // ---- native rebuild (interfaces: skills/training-fast-anything/interfaces.md)
    Tool { name: "tfa_baseline", sub: &["baseline"], desc: "The one start measurement: fta-prof runs the reference training command once under the recording shim. Writes .tfa/baseline/{prof/, spec.yaml, truth/, truth_lowp/, heldout/, rng/, speed.json, horizon.json}; low-precision, held-out and horizon come from replays after the measurement.", read_only: false, destructive: false, params: &[("entry", "string", "reference training command, e.g. \"python train.py\"", true, false), ("k", "integer", "recorded training steps (default 64)", false, false), ("budget", "number", "measurement seconds (default 60)", false, false), ("hold_budget", "number", "max recording seconds (default 120)", false, false), ("env_per_step", "integer", "env steps per training step (default from spec)", false, false), ("heldout_seeds", "integer", "held-out seeds (default 2)", false, false), ("lowp", "string", "f32 | bf16 | f16 (default one step below the reference)", false, false)] },
    Tool { name: "tfa_sol", sub: &["sol"], desc: "Speed-of-light bound from spec.yaml (and the contract when present): FLOPs/bytes per step and per env step, device peaks, minimum step time, max env-steps/s and max speedup over the baseline. Writes .tfa/sol.json.", read_only: false, destructive: false, params: &[("spec", "string", "spec.yaml (default .tfa/baseline/spec.yaml)", false, false), ("contract", "string", "contract.yaml", false, false), ("gpu", "string", "auto or a GPU name", false, false)] },
    Tool { name: "tfa_spec_ask", sub: &["spec", "ask"], desc: "Ask for a missing detail of the computation spec (module agents never see the reference). Answered by the analysis role as a new spec.yaml entry, never as code.", read_only: false, destructive: false, params: &[("question", "string", "the question", true, true), ("module", "string", "asking module", false, false), ("wait", "number", "seconds to wait for the answer", false, false)] },
    Tool { name: "tfa_contract_check", sub: &["contract", "check"], desc: "Check native/contract.yaml: one owner per buffer, every read written earlier in order or persistent, cross-stream reads guarded by an event, flag technique ids exist in the ontology, module file sets disjoint. Errors name both kernels and the buffer.", read_only: true, destructive: false, params: &[("contract", "string", "contract path (default native/contract.yaml)", false, true)] },
    Tool { name: "tfa_native_new", sub: &["native", "new"], desc: "Generate native/ from spec + contract: vendored fta-core, contract_gen.rs/.cuh (buffer structs, offsets, kernel signatures, launch wrappers, flag enum), the graph-capturing runner, one kernel file per slot with an empty body plus its technique menu and parts, per-slot L1 tests, native/run, native/status.json (all false).", read_only: false, destructive: false, params: &[("spec", "string", "", false, false), ("contract", "string", "", false, false), ("out", "string", "default native", false, false), ("force", "boolean", "overwrite generated files", false, false), ("worktrees", "boolean", "one worktree per module with slots under .tfa/wt (no reference)", false, false)] },
    Tool { name: "tfa_native_lint", sub: &["native", "lint"], desc: "Check native/ for dependence only: spawning python, linking/importing a framework or external engine (torch, jax, mujoco, ...; build.rs and Cargo.toml included), reading the reference or the truth directories. Writes .tfa/lint.json.", read_only: true, destructive: false, params: &[("dir", "string", "default native", false, false), ("only", "array", "restrict to these files/dirs", false, false)] },
    Tool { name: "tfa_card_audit", sub: &["card", "audit"], desc: "Turn the end measurement into repair items per owning module: each fta-prof finding (severity >= 0.02) with its kernel, slot kind, SOL values and a technique menu (fta-prof mapping restricted to that slot kind's placement). Writes .tfa/audit.json.", read_only: false, destructive: false, params: &[("prof", "string", "fta-prof dir (default .tfa/final/prof)", false, false), ("min_severity", "number", "default 0.02", false, false)] },
    Tool { name: "tfa_verify", sub: &["verify"], desc: "The gate. stage=true writes verify_in/ (inputs only) for the native binary; otherwise compares verify_out/ with truth: L1 per-module cases (relative to the reference's own low-precision error, NaN-prefilled outputs, one-env perturbation, held-out seeds), L2 trajectory to the horizon then distributions, L3 statistics. Updates native/status.json; one-line FAIL with owner file and reproduce command.", read_only: false, destructive: false, params: &[("stage", "boolean", "only stage verify_in/", false, false), ("layers", "string", "L1,L2,L3", false, false), ("module", "string", "only this module's L1 cases", false, false), ("case", "string", "only this case", false, false), ("fast", "boolean", "deterministic sample", false, false), ("replay", "string", "modules to replace by recorded tensors (comma list)", false, false), ("run", "string", "native binary to run with --fta-verify first", false, false), ("flags_off", "string", "FTA_OFF for run", false, false)] },
    Tool { name: "tfa_bisect", sub: &["bisect"], desc: "Isolate a verification failure: flags bisects FTA_OFF to the minimal failing flag set and the fastest passing build; modules replays recorded boundary tensors for some modules (FTA_REPLAY_MODULES) to find the failing one. Writes .tfa/bisect.json.", read_only: false, destructive: false, params: &[("run", "string", "native binary (default native/run)", false, false), ("flags", "string", "all or comma list of flags", false, false), ("modules", "string", "all or comma list of modules (oracle mixing)", false, false), ("class", "string", "perf,numerics,algorithm", false, false)] },
    Tool { name: "tfa_train_eq", sub: &["train-eq"], desc: "L4 training-outcome equivalence: native vs reference over seeds, same-samples non-inferiority and same-wall-clock comparison. background=true detaches; reference runs start after the end measurement. Writes .tfa/train_eq.json.", read_only: false, destructive: false, params: &[("native_cmd", "string", "", false, false), ("reference_cmd", "string", "", false, false), ("reference_logs", "string", "", false, false), ("seeds", "integer", "default 3", false, false), ("metric", "string", "default episodic_return", false, false), ("samples", "integer", "", false, false), ("delta", "number", "default 0.05", false, false), ("background", "boolean", "detach", false, false)] },
    Tool { name: "tfa_eval", sub: &["eval"], desc: "Skill evaluation: run = the native flow on every project in evals/projects (verify pass, speedup, per-kernel SOL %, structure similarity to the reference, repair rounds, spec questions) into evals/results/<date>/; report = compare with earlier runs.", read_only: false, destructive: false, params: &[("action", "string", "run | report", true, true), ("projects", "string", "default evals/projects", false, false), ("agents", "string", "claude | stub:<dir>", false, false)] },
    Tool { name: "tfa_go_native", sub: &["go", "--flow", "native"], desc: "Run the whole native rebuild on the project without questions: doctor, baseline, sol, design, generate, parallel module agents, final measurement, verify, audit, repair, train-eq, report. Progress in .tfa/flow.json.", read_only: false, destructive: false, params: &[("entry", "string", "reference training command", false, false), ("cpu", "boolean", "CPU path", false, false), ("agents", "string", "claude | stub:<dir>", false, false), ("max_parallel", "integer", "", false, false), ("max_repairs", "integer", "", false, false)] },
];

/// Tools that can take minutes: they accept `background: true` (run as a job, poll with tfa_job_status).
pub const LONG: &[&str] = &["tfa_bench", "tfa_check", "tfa_go", "tfa_fuzz", "tfa_profile", "tfa_record", "tfa_shadow", "tfa_selftest", "tfa_baseline", "tfa_verify", "tfa_bisect", "tfa_go_native", "tfa_eval"];

fn schema(t: &Tool) -> J {
    let mut props = serde_json::Map::new();
    let mut req = vec![];
    props.insert("path".into(), json!({"type": "string", "description": "project directory (default: server cwd)"}));
    if LONG.contains(&t.name) {
        props.insert("background".into(), json!({"type": "boolean", "description": "run as a background job and return at once; poll with tfa_job_status {name}"}));
    }
    for (n, ty, d, r, _) in t.params {
        let mut s = json!({"type": ty, "description": d});
        if *ty == "array" {
            s["items"] = json!({"type": "string"});
        }
        props.insert(n.to_string(), s);
        if *r {
            req.push(n.to_string());
        }
    }
    json!({"type": "object", "properties": props, "required": req})
}

pub fn tools_list() -> J {
    J::Array(
        TOOLS
            .iter()
            .map(|t| json!({"name": t.name, "description": t.desc, "inputSchema": schema(t),
                "annotations": {"readOnlyHint": t.read_only, "destructiveHint": t.destructive, "idempotentHint": t.read_only, "openWorldHint": false}}))
            .chain(std::iter::once(json!({"name": "tfa_result", "description": "Page through a result larger than 32 KB: result_id from delivery, optional JSON pointer, byte offset/limit.",
                "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "result_id": {"type": "string"}, "pointer": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, "required": ["result_id"]},
                "annotations": {"readOnlyHint": true, "destructiveHint": false}})))
            .collect(),
    )
}

/// Build the CLI argv for a tool call.
pub fn argv(t: &Tool, args: &J) -> Res<Vec<String>> {
    let mut v: Vec<String> = vec!["--json".into()];
    if let Some(p) = args["path"].as_str() {
        v.push("--project".into());
        v.push(p.into());
    }
    v.extend(t.sub.iter().map(|s| s.to_string()));
    let mut tail: Vec<String> = vec![];
    for (n, ty, _, req, pos) in t.params {
        let val = &args[*n];
        if val.is_null() {
            if *req {
                return err(format!("missing required argument `{n}`"));
            }
            continue;
        }
        let flag = format!("--{}", n.replace('_', "-"));
        let as_s = |x: &J| x.as_str().map(String::from).unwrap_or_else(|| x.to_string());
        if *pos {
            v.push(as_s(val));
        } else if (*n == "command" || *n == "args") && *ty == "array" {
            tail = val.as_array().ok_or(format!("`{n}` must be an array"))?.iter().map(as_s).collect();
        } else if *ty == "boolean" {
            if val.as_bool() == Some(true) {
                v.push(flag);
            }
        } else if *ty == "array" {
            for x in val.as_array().ok_or(format!("`{n}` must be an array"))? {
                v.push(flag.clone());
                v.push(as_s(x));
            }
        } else {
            v.push(flag);
            v.push(as_s(val));
        }
    }
    if !tail.is_empty() {
        v.push("--".into());
        v.extend(tail);
    }
    Ok(v)
}

fn results_dir(project: &Path) -> std::path::PathBuf {
    tfa_dir(project).join("results")
}

/// Apply the delivery budget: big results are stored and summarized.
pub fn deliver(project: &Path, value: J) -> J {
    let s = value.to_string();
    if s.len() <= BUDGET {
        return value;
    }
    let id = format!("r{}-{}", now(), &sha256(s.as_bytes())[..8]);
    let _ = write_json(&results_dir(project).join(format!("{id}.json")), &value);
    let mut summary = serde_json::Map::new();
    if let Some(o) = value.as_object() {
        for (k, x) in o {
            let xs = x.to_string();
            summary.insert(k.clone(), if xs.len() <= 512 { x.clone() } else { json!(format!("<{} bytes, page with tfa_result pointer /{k}>", xs.len())) });
        }
    }
    summary.insert("delivery".into(), json!({"result_id": id, "bytes": s.len(), "budget": BUDGET, "how": "call tfa_result {result_id, pointer?, offset?, limit?}"}));
    J::Object(summary)
}

pub fn result_page(project: &Path, id: &str, pointer: Option<&str>, offset: usize, limit: usize) -> Res<J> {
    if !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
        return err("bad result_id");
    }
    let v = read_json(&results_dir(project).join(format!("{id}.json")))?;
    let sub = match pointer {
        Some(p) if !p.is_empty() => v.pointer(p).cloned().ok_or(format!("pointer {p} not found"))?,
        _ => v,
    };
    let s = serde_json::to_string_pretty(&sub).unwrap();
    let lim = limit.clamp(1, BUDGET);
    let mut a = offset.min(s.len());
    while !s.is_char_boundary(a) {
        a -= 1;
    }
    let mut b = (a + lim).min(s.len());
    while !s.is_char_boundary(b) {
        b -= 1;
    }
    Ok(json!({"result_id": id, "pointer": pointer, "offset": a, "next_offset": if b < s.len() { json!(b) } else { J::Null }, "total_bytes": s.len(), "chunk": &s[a..b]}))
}

fn call_tool(name: &str, args: &J) -> J {
    let project = args["path"].as_str().map(std::path::PathBuf::from).unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
    if name == "tfa_result" {
        return match result_page(&project, args["result_id"].as_str().unwrap_or(""), args["pointer"].as_str(), args["offset"].as_u64().unwrap_or(0) as usize, args["limit"].as_u64().unwrap_or(BUDGET as u64) as usize) {
            Ok(v) => json!({"content": [{"type": "text", "text": v["chunk"].as_str().unwrap_or("")}], "structuredContent": v}),
            Err(e) => json!({"isError": true, "content": [{"type": "text", "text": e}], "structuredContent": {"verdict": "fail", "error": e}}),
        };
    }
    let Some(t) = TOOLS.iter().find(|t| t.name == name) else {
        return json!({"isError": true, "content": [{"type": "text", "text": format!("unknown tool {name}")}], "structuredContent": {"verdict": "fail", "error": "unknown tool"}});
    };
    let av = match argv(t, args) {
        Ok(v) => v,
        Err(e) => return json!({"isError": true, "content": [{"type": "text", "text": e}], "structuredContent": {"verdict": "fail", "error": e, "fix": "pass the required arguments"}}),
    };
    if LONG.contains(&t.name) && args["background"].as_bool() == Some(true) {
        let job = format!("{}-{}", t.name.trim_start_matches("tfa_"), now());
        let skip = if av.get(1).map(|s| s.as_str()) == Some("--project") { 3 } else { 1 };
        return match crate::jobs::start_self(&project, &job, &av[skip..], None) {
            Ok(o) => json!({"content": [{"type": "text", "text": o.data.to_string()}], "structuredContent": o.data}),
            Err(e) => json!({"isError": true, "content": [{"type": "text", "text": e}], "structuredContent": {"verdict": "fail", "error": e}}),
        };
    }
    let exe = std::env::current_exe().unwrap_or_default();
    let out = std::process::Command::new(exe).args(&av).current_dir(&project).stdin(std::process::Stdio::null()).output();
    let (code, stdout, stderr) = match out {
        Ok(o) => (o.status.code().unwrap_or(1), String::from_utf8_lossy(&o.stdout).to_string(), String::from_utf8_lossy(&o.stderr).to_string()),
        Err(e) => (1, String::new(), e.to_string()),
    };
    let mut v: J = serde_json::from_str(stdout.trim()).unwrap_or_else(|_| json!({"output": stdout.trim(), "stderr": clip(&stderr, 4000)}));
    if !v.is_object() {
        v = json!({"output": v});
    }
    let failed = code != 0 || v["verdict"] == "fail";
    if v.get("verdict").is_none() {
        v["verdict"] = json!(if failed { "fail" } else { "info" });
    }
    if failed && v.get("error").is_none() && !stderr.trim().is_empty() {
        v["error"] = json!(clip(stderr.trim(), 4000));
    }
    let v = deliver(&project, v);
    let text = v.to_string();
    let mut r = json!({"content": [{"type": "text", "text": text}], "structuredContent": v});
    if failed {
        r["isError"] = json!(true);
    }
    r
}

pub const SKILL: &str = include_str!("../../skills/training-fast-anything/SKILL.md");
pub const RESOURCES: &[(&str, &str)] = &[
    ("SKILL.md", SKILL),
    ("numerics.md", include_str!("../../skills/training-fast-anything/numerics.md")),
    ("workflow.md", include_str!("../../skills/training-fast-anything/workflow.md")),
    ("domains/rl-env.md", include_str!("../../skills/training-fast-anything/domains/rl-env.md")),
    ("domains/llm.md", include_str!("../../skills/training-fast-anything/domains/llm.md")),
    ("domains/sim.md", include_str!("../../skills/training-fast-anything/domains/sim.md")),
    ("domains/kernels.md", include_str!("../../skills/training-fast-anything/domains/kernels.md")),
];

fn rules_text() -> String {
    std::fs::read_to_string(std::env::current_dir().unwrap_or_default().join(".tfa").join("RULES.md")).unwrap_or_default()
}

fn prompt(name: &str, args: &J) -> Option<J> {
    let body = match name {
        "speed_up_training" => format!("{SKILL}\n\n---\nUser rules (.tfa/RULES.md):\n{}\n---\nSpeed up this training run: {}", rules_text(), args["command"].as_str().unwrap_or("(find out how training is started)")),
        "port_kernel" => format!("{SKILL}\n\n---\nUser rules (.tfa/RULES.md):\n{}\n---\nOptimize unit `{}`: tfa_record, write the candidate, tfa_diff until it passes, tfa_gate, tfa_bench. Never edit recordings or tolerance.", rules_text(), args["unit"].as_str().unwrap_or("?")),
        _ => return None,
    };
    Some(json!({"description": name, "messages": [{"role": "user", "content": {"type": "text", "text": body}}]}))
}

pub fn handle(req: &J) -> Option<J> {
    let id = req.get("id").cloned();
    let method = req["method"].as_str().unwrap_or("");
    let params = &req["params"];
    let result: Result<J, (i64, String)> = match method {
        "initialize" => Ok(json!({
            "protocolVersion": params["protocolVersion"].as_str().unwrap_or(PROTOCOL),
            "capabilities": {"tools": {"listChanged": false}, "prompts": {"listChanged": false}, "resources": {"listChanged": false}},
            "serverInfo": {"name": "tfa", "version": env!("CARGO_PKG_VERSION")},
            "instructions": "fast-train-anything: rebuild a training program natively (Rust host + CUDA kernels) and prove it is still correct. Native flow (default): tfa_doctor -> tfa_baseline (one start measurement) -> tfa_spec_ask / tfa_sol -> write native/contract.yaml -> tfa_contract_check -> tfa_native_new (skeleton; slot files carry their technique menu) -> fill slots -> tfa_verify (L1-L3 gate) -> tfa_card_audit -> tfa_report native=true; or tfa_go_native for the whole loop. Per-function patch flow: tfa_profile -> tfa_plan -> tfa_init/tfa_record -> candidate -> tfa_diff -> tfa_gate -> tfa_bench -> tfa_enable. Look techniques up with tfa_onto_search (one hit per technique; rejected placements hidden), then tfa_explain one id. Read tfa_rules first. Never edit recordings or loosen tolerance yourself. Never block on long work: L4/training-outcome checks go through tfa_job_start, long tools take background=true; poll tfa_job_status and keep working meanwhile.",
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({"tools": tools_list()})),
        "tools/call" => Ok(call_tool(params["name"].as_str().unwrap_or(""), &params.get("arguments").cloned().unwrap_or(json!({})))),
        "prompts/list" => Ok(json!({"prompts": [
            {"name": "speed_up_training", "description": "Full flow on a training command", "arguments": [{"name": "command", "required": false}]},
            {"name": "port_kernel", "description": "Optimize one recorded unit", "arguments": [{"name": "unit", "required": true}]}]})),
        "prompts/get" => prompt(params["name"].as_str().unwrap_or(""), &params["arguments"]).ok_or((-32602, "unknown prompt".into())),
        "resources/list" => Ok(json!({"resources": RESOURCES.iter().map(|(n, _)| json!({"uri": format!("tfa://skills/training-fast-anything/{n}"), "name": n, "mimeType": "text/markdown"})).collect::<Vec<_>>()})),
        "resources/read" => {
            let uri = params["uri"].as_str().unwrap_or("");
            RESOURCES.iter().find(|(n, _)| uri.ends_with(&format!("/{n}"))).map(|(_, t)| json!({"contents": [{"uri": uri, "mimeType": "text/markdown", "text": t}]})).ok_or((-32602, format!("unknown resource {uri}")))
        }
        m if m.starts_with("notifications/") => return None,
        _ => Err((-32601, format!("method not found: {method}"))),
    };
    let id = id?;
    Some(match result {
        Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
        Err((c, m)) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": c, "message": m}}),
    })
}

pub fn serve() {
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<J>(&line) {
            Ok(req) => handle(&req),
            Err(e) => Some(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": e.to_string()}})),
        };
        if let Some(r) = resp {
            let _ = writeln!(out, "{r}");
            let _ = out.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn argv_mapping() {
        let t = TOOLS.iter().find(|t| t.name == "tfa_init").unwrap();
        let a = argv(t, &json!({"unit": "u", "sources": ["a.py", "b.py"], "force": true, "original": "python x.py"})).unwrap();
        assert_eq!(a, vec!["--json", "init", "u", "--original", "python x.py", "--sources", "a.py", "--sources", "b.py", "--force"]);
        let p = TOOLS.iter().find(|t| t.name == "tfa_profile").unwrap();
        assert_eq!(argv(p, &json!({"command": ["python", "t.py"]})).unwrap(), vec!["--json", "profile", "--", "python", "t.py"]);
        assert!(argv(t, &json!({})).is_err());
        let js = TOOLS.iter().find(|t| t.name == "tfa_job_start").unwrap();
        assert_eq!(argv(js, &json!({"name": "l4", "command": ["python", "eq.py"], "timeout": 600})).unwrap(), vec!["--json", "job", "start", "l4", "--timeout", "600", "--", "python", "eq.py"]);
        let st = TOOLS.iter().find(|t| t.name == "tfa_job_status").unwrap();
        assert_eq!(argv(st, &json!({})).unwrap(), vec!["--json", "job", "status"]);
        let b = TOOLS.iter().find(|t| t.name == "tfa_bench").unwrap();
        assert_eq!(argv(b, &json!({"unit": "u", "budget": 30, "no_steady": true, "background": true})).unwrap(), vec!["--json", "bench", "--unit", "u", "--budget", "30", "--no-steady"]);
        assert!(schema(b)["properties"]["background"].is_object());
    }
    #[test]
    fn paging() {
        let dir = std::env::temp_dir().join(format!("tfa-mcp-page-{}", std::process::id()));
        let big = json!({"verdict": "info", "rows": (0..5000).map(|i| format!("row {i}")).collect::<Vec<_>>()});
        let d = deliver(&dir, big);
        let id = d["delivery"]["result_id"].as_str().unwrap().to_string();
        let p = result_page(&dir, &id, Some("/rows"), 0, 1000).unwrap();
        assert!(p["chunk"].as_str().unwrap().contains("row 0"));
        assert!(p["next_offset"].is_number());
        let _ = std::fs::remove_dir_all(dir);
    }
    #[test]
    fn protocol_basics() {
        let r = handle(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})).unwrap();
        assert_eq!(r["result"]["serverInfo"]["name"], "tfa");
        let l = handle(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})).unwrap();
        let names: Vec<&str> = l["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
        for n in ["tfa_profile", "tfa_plan", "tfa_query", "tfa_explain", "tfa_record", "tfa_diff", "tfa_fuzz", "tfa_bench", "tfa_compare", "tfa_gate", "tfa_enable", "tfa_disable", "tfa_shadow", "tfa_report", "tfa_status", "tfa_rules", "tfa_log", "tfa_doctor", "tfa_selftest", "tfa_result", "tfa_card", "tfa_card_coverage", "tfa_card_build", "tfa_job_start", "tfa_job_status", "tfa_job_stop"] {
            assert!(names.contains(&n), "{n}");
        }
        assert!(handle(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"})).is_none());
        let res = handle(&json!({"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": "tfa://skills/training-fast-anything/numerics.md"}})).unwrap();
        assert!(res["result"]["contents"][0]["text"].as_str().unwrap().len() > 100);
        let pr = handle(&json!({"jsonrpc": "2.0", "id": 4, "method": "prompts/get", "params": {"name": "port_kernel", "arguments": {"unit": "u"}}})).unwrap();
        assert!(pr["result"]["messages"][0]["content"]["text"].as_str().unwrap().contains("unit `u`"));
    }
}
