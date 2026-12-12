---
name: training-fast-anything
description: Make any training run (RL, simulation-based learning) dramatically faster by redesigning it from scratch as a native program — Rust host + CUDA C++ kernels, physics engine included — and proving it still computes the same thing. Use when the user wants training, an environment step, a simulator or a training loop to run faster, or says "make this training fast". Drives the `tfa` CLI / MCP tools (tfa_*), the `fta-prof` profiler and the technique ontology.
---

# training-fast-anything

**Goal.** Take the user's training code as the reference and build a new native program — Rust host, CUDA C++ kernels, simulator included — that computes the same thing as fast as the hardware allows. This is a from-scratch redesign: the reference yields a computation spec and truth data; the new program is designed from the spec. No questions to the user.

**Done** means all of:
- `native/status.json` shows every L1–L3 case `pass: true` (only `tfa verify` writes it);
- `.tfa/REPORT.md` exists (`tfa report --native`): start vs. end speed, % of speed-of-light per kernel, verification, repairs, how to build and run.
L4 (training-outcome equivalence) keeps running in the background and is added to the report when it finishes. Speed is reported as measured; there is no target multiplier.

**Worked example:** `examples/cartpole-native/` — reference → spec → contract → generated skeleton → filled slots → verify output → report. When unsure what something should look like, look there.

## Flow

| # | step | command | who |
|---|---|---|---|
| 0 | doctor | `tfa doctor` | you |
| 1 | baseline (the one start measurement) | `tfa baseline --entry "<training command>"` — one `fta-prof` profile run records speed, bottlenecks, `spec.yaml`, truth, RNG draws and module-boundary tensors; low-precision truth, held-out cases and the divergence horizon are replayed afterwards | you |
| 2 | bound | `tfa sol` | you |
| 3 | plan | write `native/contract.yaml` (kernels, slot kind and parts per kernel, buffers, order, streams/events, flags), `tfa contract check` — brief `agents/planner.md` | planner |
| 4 | generate | `tfa native new --worktrees` — fast structure built in (arena, SoA buffers, streams, one-graph runner), one file per kernel slot with its technique menu, L1 tests, `status.json`, one worktree per module | planner |
| 5 | fill, in parallel | one worker per module with slots, in its worktree — brief `agents/worker.md`; spec gaps go through `tfa spec ask` | workers |
| 6 | final (the one end measurement) | merge worktrees, `cargo build --release`, `fta-prof run --contract native/contract.yaml --mode deep --top-k 3 -- native/run --fta-final` | you |
| 7 | judge | `tfa verify` (the gate), `tfa card audit` (bottlenecks → repair items with a technique menu), `tfa native lint` | harness |
| 8 | repair, only when 7 reports something | `tfa bisect --flags all --modules all` for verify failures; one repair agent per item (`agents/repair.md`); back to 6. Keep the fastest build that passes | repair agents |
| 9 | L4 | `tfa train-eq --background` | you |
| 10 | report | `tfa report --native` | you |

`tfa go --flow native --project <dir>` runs the whole table.

## Where things are
- Fast structure and techniques: most techniques live inside the base parts (`native/fta-core/parts/*.yaml` lists what each part embeds) and the generated skeleton. Choices specific to a slot (integrator, contact handling, …) are listed as a menu at the top of each slot file. Where every ontology technique is applied: `ontology/cards/placement/*.yaml` (`tfa card coverage --placement`). Look up evidence with `tfa plan` / `tfa explain <id>`; module cards by pillar: `tfa card <module>`.
- Measurement: `fta-prof` (`tools/`), 60 s budget per run, stops at steady state. Compare runs with `fta-prof diff`.
- Verification: `verify.md` (relative tolerance vs. the reference's own low-precision error, sentinel-filled outputs, held-out cases, problem size fixed by the spec). Spec format: `spec.md`. Contract format: `contract.md`. Interfaces: `interfaces.md`.
- Failures print what to do next: the failing buffer/step/env, the owning file, a reproduce command and a hint. Details are in `.tfa/*.json`.
- Plugin hooks keep the few hard invariants: reference, truth, tolerances, `status.json`, generated files and `fta-core` are not edited by hand (change the contract and regenerate instead); workers do not read the reference; a worker's turn ends only when its build and L1 pass.
- Single-function record/diff/gate/bench tools for checking one function: `workflow.md`.
- Domain notes with example contracts and common pitfalls: `domains/*.md`.
