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
- `tfa report` wrote `.tfa/REPORT.md` — a few lines: start speed, end speed, the two lower bounds, verify pass. A slowdown is written as a slowdown. It also writes `.tfa/final/report.html`, one self-contained page for the user: start vs end speed, per-kernel `fta-prof diff`, the end flame graph, findings with expected gain, the judge decision per round and each agent's code diff (`tfa report --open` opens it).

L4 (training-outcome equivalence) runs in the background and joins the report when it finishes.

**Contract shape:** `contract-shape.md` — every field with a small 2D particle example. `harness/tests/fixtures/cartpole_ppo/` is FTA's own eval and test fixture.

## Living spec (one per project)
- First use bootstraps SPEC.md, spec/steps, glossary, lint (`tfa baseline`, `tfa go`, `tfa native new` or `tfa bootstrap`; idempotent, never overwrites).
- `SPEC.md` is the one living spec, in English, for agents: glossary, blocking unknowns, design, claims, kernel slots, open change requests, latest measurements. It states only what is true now; superseded text is deleted, not marked old.
- Every claim is `- [claim S-<n>] ... (spec/steps/NN_name.ext)`; each step is a small runnable program that reproduces it. `tfa spec check` runs the steps and fails on a claim without a step, a step without a claim, unused glossary terms, folded requests left in place, history words.
- Spec first: the planner writes SPEC.md (glossary, design, claims) with the contract and folds or rejects every open change request in each plan and replan task; then the flow regenerates and verifies. Planned (SPEC.md CR-13): a separate spec-keeper agent (`agents/spec-keeper.md`) in the loop after every change request, verify failure and end measurement.
- No comments in code FTA produces (generated, slots, repairs, glue): code plus steps is the documentation; `tfa native lint` rule `comment` and the stop hook enforce it.
- Words: FTA terms in `GLOSSARY.md`, domain terms in SPEC.md `## Glossary`; use only those (`tfa glossary check`).

## Flow

| # | step | command | who |
|---|---|---|---|
| 0 | doctor | `tfa doctor` | flow |
| 1 | start measurement (once) | `tfa baseline --entry "<training command>"` — one `fta-prof` run records speed, bottlenecks, `spec.yaml`, truth, RNG draws and module-boundary tensors | flow |
| 2 | bounds | `tfa sol` | flow |
| 3 | design by model | blocking unknowns from `.tfa/baseline/prof/summary.json` and `.tfa/sol.json` (contract `unknowns:`); SPEC.md (glossary, design, claims) + steps, `native/contract.yaml`, `tfa contract check` (incl. units, mutated_by, kernel resources vs device, glossary, open change requests), `tfa spec check`, `tfa sol`: pick each kernel's design from its bound and `predicted_us` | planner — `agents/planner.md` |
| 4 | generate | `tfa sol`, then `tfa native new --worktrees` — fast structure built in, one file per kernel slot with its design, predicted µs and technique menu, L1 tests, `status.json`, one worktree per module | flow |
| 5 | fill once, in parallel | one worker per module writes every slot once; the harness builds and checks L1; spec gaps via `tfa spec ask`; a contract that does not fit → `tfa contract request` | workers — `agents/worker.md` |
| 6 | end check | merge, `cargo build --release` (build errors go to the owning module's repair), `tfa verify`, one `fta-prof` end measurement, per-kernel predicted vs measured recalibrates the cost model | flow |
| 7 | judge | `tfa judge` decides stop, repair, diagnose, replan, return to planner or fix the cost model (`agents/judge.md`); per-kernel predicted vs measured replaces SPEC.md `## Measurements` | flow |
| 8 | repair | `--max-repairs N` bounds verify-failure rounds, `--speed-repairs N` speed rounds; the harness profiles the named kernels and puts the numbers in each item; each repair runs the verify command in its prompt | repair — `agents/repair.md` |
| 9 | L4 | `tfa train-eq` (background) | flow |
| 10 | report | `tfa report` | flow |

`tfa go --project <dir>` runs the whole table and launches each role as its own agent with `FTA_ROLE`, `FTA_MODULE` set (`interfaces.md` §6) and its brief.

## Where things are
- Techniques: most live inside the fta-core parts (`native/fta-core/parts/*.yaml` lists what each embeds) and the generated skeleton; slot-specific choices (integrator, contact handling, …) are a menu at the top of each slot file. Placement of every ontology technique: `ontology/cards/placement/*.yaml` (`tfa onto update` gates it). Evidence: `tfa onto search "<bottleneck or idea>"`, `tfa explain <id>`.
- Measurement: `fta-prof` (`tools/`), 60 s budget, stops at steady state.
- Formats: `spec.md`, `contract.md`, `contract-shape.md`, `verify.md`, `interfaces.md`, `GLOSSARY.md`. Commands and files: `workflow.md`.
- Failures print the next action: failing buffer/step/env, owning file, reproduce command, hint, and `next:` pointers (verify fail → `tfa bisect`). On a Diagnose the harness runs `fta-prof run --mode deep`, `fta-prof disasm`, `fta-prof check` (racecheck, nan) and `tfa native resources` itself and hands the numbers to the repair. Details in `.tfa/*.json`.
- Tools: `harness/tool_registry.yaml` lists every `tfa` and `fta-prof` tool with its tier (core: MCP for a role; flow: run by `tfa go`; CLI only: FTA release tools), roles and a "Use when" line; `tfa mcp --role planner|worker|repair` lists at most 10 core tools per role. fta-prof tools: `run`, `check`, `disasm`, `roofline` (flow, run by the harness); `diff`, `flame`, `findings`, `report` (flow, run by `tfa report` for the run report); `launch`, `attach`, `daemon`, `trigger`, `symbolize` (CLI only, for watching long runs). Every call appends `.tfa/tool_usage.jsonl`; `tfa eval report` rolls it up per tool.
- Hooks hold the hard invariants: reference, truth, tolerances, `status.json`, generated files and `fta-core` change only through the contract and regeneration; the planner is the one role that reads the reference; a worker's or repair's turn ends with code free of comments; a repair's turn ends when its build and L1 pass.
- Existing native project that cannot be recorded: the program stays the frozen reference; `tfa baseline --entry "<cmd>" --external-oracle "<its own check>"` registers its check as the truth source (run with `FTA_NATIVE_RUN=native/run` at report time). Changing a native reference in place is planned (SPEC.md CR-30, evolve mode).
- Domain notes (module split, pitfalls): `domains/rl-env.md`, `domains/sim.md`.
- Planned (SPEC.md CR-25): open design questions in every plan and replan task, closed by `tfa sol` scores.
