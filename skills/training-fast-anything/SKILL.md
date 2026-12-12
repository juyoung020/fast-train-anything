---
name: training-fast-anything
description: Make any training run (RL, simulation-based learning) dramatically faster by redesigning it from scratch as a native program — Rust host + CUDA C++ kernels, physics engine included — and proving it still computes the same thing. Use when the user wants training, an environment step, a simulator or a training loop to run faster, or says "make this training fast". Drives the `tfa` CLI / MCP tools (tfa_*), the `fta-prof` profiler and the technique ontology.
---

# training-fast-anything

**Goal.** Take the user's training code as the reference and build a new native program — Rust host, CUDA C++ kernels, simulator included — that computes the same thing as fast as the hardware allows. This is a from-scratch design, not a port or a patch: the reference yields a computation spec and truth data; the new program is designed from the spec, at the spec's full problem size. No questions to the user.

**Speed.** `tfa sol` gives two lower bounds on step time: the **design lower bound** (sum of the contract kernels' bounds) and the **ideal lower bound** (the whole step's work on this device). Aim below them: reaching a bound means the design or the work itself can change (fuse, move fewer bytes, drop a pass). There is no target multiplier; correctness is the only gate.

## Done
- `native/status.json` shows every L1–L3 case `pass: true` (only `tfa verify` writes it), and
- `tfa report --native` wrote `.tfa/REPORT.md` — a few lines: start speed, end speed, the two lower bounds, verify pass. A slowdown is written as a slowdown.

L4 (training-outcome equivalence) runs in the background and joins the report when it finishes.

**Worked example:** `examples/cartpole-native/` — reference → spec → contract → generated skeleton → filled slots → verify output → report. When unsure what something should look like, look there.

## Flow

| # | step | command | who |
|---|---|---|---|
| 0 | doctor | `tfa doctor` | you |
| 1 | start measurement (once) | `tfa baseline --entry "<training command>"` — one `fta-prof` run records speed, bottlenecks, `spec.yaml`, truth, RNG draws and module-boundary tensors | you |
| 2 | bounds | `tfa sol` | you |
| 3 | design by model | `native/contract.yaml`, `tfa contract check`, `tfa sol` again: pick each kernel's design from its bound and calibrated `predicted_us`, write `design: …; predicted …` into its `doc:` | planner — `agents/planner.md` |
| 4 | generate | `tfa native new --worktrees` — fast structure built in, one file per kernel slot with its design, predicted µs and technique menu, L1 tests, `status.json`, one worktree per module | planner |
| 5 | fill once, in parallel | one worker per module; writes the design once — no builds, tests, verify or timing by agents; spec gaps via `tfa spec ask` | workers — `agents/worker.md` |
| 6 | end check (machine only, once) | merge, `cargo build --release` (on errors: one compile-fix pass with the first error lines), `tfa verify`, one `fta-prof` end measurement, per-kernel predicted vs measured recalibrates the cost model | harness |
| 7 | report | pass/fail and a few numbers; a failure or speed gap is reported, not chased | harness |
| 8 | repair (opt-in only) | `tfa go --flow native --max-repairs N` for verify failures, `--speed-repairs N` for the speed gap (`tfa card audit` checks repairs) | repair — `agents/repair.md`; judge — `agents/judge.md` picks the next item |
| 9 | L4 | `tfa train-eq` (background) | you |
| 10 | report | `tfa report --native` | you |

`tfa go --flow native --project <dir>` runs the whole table. Launch each role as its own agent with `FTA_ROLE`, `FTA_MODULE` set (`interfaces.md` §8) and its brief as the prompt.

## Where things are
- Techniques: most live inside the fta-core parts (`native/fta-core/parts/*.yaml` lists what each embeds) and the generated skeleton; slot-specific choices (integrator, contact handling, …) are a menu at the top of each slot file. Placement of every ontology technique: `ontology/cards/placement/*.yaml` (`tfa card coverage --placement`). Evidence: `tfa plan`, `tfa explain <id>`; module cards: `tfa card <module>`.
- Measurement: `fta-prof` (`tools/`), 60 s budget, stops at steady state.
- Formats: `spec.md`, `contract.md`, `verify.md`, `interfaces.md`. Commands and files: `workflow.md`.
- Failures print the next action: failing buffer/step/env, owning file, reproduce command, hint. Details in `.tfa/*.json`.
- Hooks hold the hard invariants: reference, truth, tolerances, `status.json`, generated files and `fta-core` are not hand-edited (change the contract and regenerate); workers do not read the reference; a worker's turn ends only when its build and L1 pass.
- Domain notes (example contract shape, pitfalls): `domains/rl-env.md`, `domains/sim.md`.
