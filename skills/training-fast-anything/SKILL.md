---
name: training-fast-anything
description: Make any training run (RL, simulation-based learning) dramatically faster by redesigning it from scratch as a native program — Rust host + CUDA C++ kernels, physics engine included — and proving it still computes the same thing. Use when the user wants training, an environment step, a simulator or a training loop to run faster, or says "make this training fast". Drives the `tfa` CLI / MCP tools (tfa_*), the `fta-prof` profiler and the technique ontology.
---

# training-fast-anything

**Ownership.** You (Claude) are the owner of the native program FTA builds: its design, spec and code quality are yours for the long run. Act as the owner: redesign when the structure is wrong, keep the code base clean, and evolve the spec.

**Goal.** Take the user's training code as the reference and build a new native program — Rust host, CUDA C++ kernels, simulator included — that computes the same thing as fast as the hardware allows. This is a from-scratch design: the reference yields a computation spec and truth data; the new program is designed from the spec, at the spec's full problem size. No questions to the user.

**Speed.** `tfa sol` gives two lower bounds on step time: the **design lower bound** (sum of the contract kernels' bounds) and the **ideal lower bound** (the whole step's work on this device). Aim below them: reaching a bound means the design or the work itself can change (fuse, move fewer bytes, drop a pass). There is no target multiplier; correctness is the only gate.

## Done
- `native/status.json` shows every L1–L3 case `pass: true` (only `tfa verify` writes it), and
- `tfa report` wrote `.tfa/REPORT.md` — a few lines: start speed, end speed, the two lower bounds, verify pass. A slowdown is written as a slowdown.

L4 (training-outcome equivalence) runs in the background and joins the report when it finishes.

**Worked example:** `harness/tests/fixtures/cartpole_ppo/` — `reference.py`, `spec.yaml`, `contract.yaml` (with units, mutated_by). When unsure what a contract should look like, look there.

## Living spec (one per project)
- First use bootstraps SPEC.md, spec/steps, glossary, lint (`tfa baseline`, `tfa go`, `tfa native new` or `tfa bootstrap`; idempotent, never overwrites).
- `SPEC.md` is the one living spec, in English, for agents: glossary, blocking unknowns, design, claims, kernel slots, open change requests, latest measurements. It states only what is true now; superseded text is deleted, not marked old.
- Every claim is `- [claim S-<n>] ... (spec/steps/NN_name.ext)`; each step is a small runnable program that reproduces it. `tfa spec check` runs the steps and fails on a claim without a step, a step without a claim, unused glossary terms, Avoid words, folded requests left in place, history words.
- Spec first: the spec-keeper (`agents/spec-keeper.md`) updates SPEC.md and steps after every change request, verify failure and end measurement, prunes what became untrue, then the contract and code are regenerated, then verify. Run it after each of those events; `tfa go` does not launch it yet (FTA SPEC.md CR-13).
- No comments in code FTA produces (generated, slots, repairs, glue): code plus steps is the documentation; `tfa native lint` rule `comment` and the stop hook enforce it.
- Words: FTA terms in `GLOSSARY.md`, domain terms in SPEC.md `## Glossary`; use only those (`tfa glossary check`).

## Flow

| # | step | command | who |
|---|---|---|---|
| 0 | doctor | `tfa doctor` | you |
| 1 | start measurement (once) | `tfa baseline --entry "<training command>"` — one `fta-prof` run records speed, bottlenecks, `spec.yaml`, truth, RNG draws and module-boundary tensors | you |
| 2 | bounds | `tfa sol` | you |
| 3 | design by model | measure each blocking unknown first (contract `unknowns:`); SPEC.md + steps, `native/contract.yaml`, `tfa contract check` (incl. units, mutated_by, kernel resources vs device, glossary, open change requests), `tfa spec check`, `tfa sol` again: pick each kernel's design from its bound and `predicted_us` | planner — `agents/planner.md` |
| 4 | generate | `tfa native new --worktrees` — fast structure built in, one file per kernel slot with its design, predicted µs and technique menu, L1 tests, `status.json`, one worktree per module | planner |
| 5 | fill once, in parallel | one worker per module; writes the design once — no builds, tests, verify or timing; spec gaps via `tfa spec ask`; cannot follow the contract → `tfa contract request` (never a silent deviation) | workers — `agents/worker.md` |
| 6 | end check (machine only, once) | merge, `cargo build --release` (on errors: one compile-fix pass with the first error lines), `tfa verify`, one `fta-prof` end measurement, per-kernel predicted vs measured recalibrates the cost model | harness |
| 7 | report | pass/fail and a few numbers; per-kernel predicted vs measured and the bottleneck replace SPEC.md `## Measurements`; not done while a change request is open | harness, then spec-keeper |
| 8 | repair (opt-in only) | `tfa go --max-repairs N` for verify failures, `--speed-repairs N` for the speed gap (`tfa card audit` checks repairs) | repair — `agents/repair.md`; judge — `agents/judge.md` picks the next item |
| 9 | L4 | `tfa train-eq` (background) | you |
| 10 | report | `tfa report` | you |

`tfa go --project <dir>` runs the whole table. Launch each role as its own agent with `FTA_ROLE`, `FTA_MODULE` set (`interfaces.md` §8) and its brief as the prompt.

## Where things are
- Techniques: most live inside the fta-core parts (`native/fta-core/parts/*.yaml` lists what each embeds) and the generated skeleton; slot-specific choices (integrator, contact handling, …) are a menu at the top of each slot file. Placement of every ontology technique: `ontology/cards/placement/*.yaml` (`tfa card coverage --placement`). Evidence: `tfa onto search "<bottleneck or idea>"`, `tfa explain <id>`; module cards: `tfa card <module>`.
- Measurement: `fta-prof` (`tools/`), 60 s budget, stops at steady state.
- Formats: `spec.md`, `contract.md`, `verify.md`, `interfaces.md`, `GLOSSARY.md`. Commands and files: `workflow.md`.
- Failures print the next action: failing buffer/step/env, owning file, reproduce command, hint, and `next:` pointers (verify fail → `tfa bisect`; judge Diagnose → `fta-prof run --mode deep`, `fta-prof check`). Details in `.tfa/*.json`.
- Tools: `harness/tool_registry.yaml` lists every `tfa` and `fta-prof` tool with its tier (core, on demand, CLI only), roles and a "Use when" line; `tfa mcp --role planner|spec` lists at most 10 core tools per role. Every call appends `.tfa/tool_usage.jsonl`; `tfa eval report` rolls it up per tool.
- Hooks hold the hard invariants: reference, truth, tolerances, `status.json`, generated files and `fta-core` are not hand-edited (change the contract and regenerate); workers do not read the reference; no turn of a worker or repair ends with comments in code; workers are never made to build or test — only a repair's turn ends when its build and L1 pass.
- Existing native project that cannot be recorded: the program stays the frozen reference; `tfa baseline --entry "<cmd>" --external-oracle "<its own check>"` registers its check as the truth source (run with `FTA_NATIVE_RUN=native/run` at report time). No in-place patch mode.
- Domain notes (example contract shape, pitfalls): `domains/rl-env.md`, `domains/sim.md`.
