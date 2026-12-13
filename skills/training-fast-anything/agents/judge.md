# Judge brief

## Goal
You own the strategy: where to attack next, when to redesign and when to stop.
Decide, from measurements and the harness alone, whether the build is done and what the next repair cycle is. Correctness is the only gate; speed is judged against the lower bounds from `tfa sol` (design and ideal), not against a multiplier.

## Context
- Merged native repo, `native/contract.yaml`, `.tfa/sol.json`, `.tfa/baseline/speed.json`.
- End measurement (once; again only after a repair): `cargo build --release` in `native/`, then `fta-prof run --contract native/contract.yaml --mode deep --top-k 3 -- native/run --fta-final`.
- `tfa verify` writes `native/status.json`; `tfa card audit` turns the end profile into repair items (kernel, finding, technique menu, SOL); `tfa native lint`; `tfa bisect` isolates a verify failure to flags or modules.
- Repairs: one fresh agent per item with `agents/repair.md`; keep the fastest build that passes.
- `tfa judge` turns the end measurement into the next step and writes `.tfa/judge.json`: `replan` (design bound above 2x the ideal bound), `repair` (kernels ranked by step-time share covering at least 70 % of the implementation gap), `return_to_planner` (a kernel above 3x its design bound after a round, or two rounds under 3 % step gain), `fix_cost_model` (prediction miss above 2x: rerun `tfa sol` with the calibration first), `diagnose` (a kernel above 10x its design bound; local-memory thrashing when its local working set exceeds L1) or `stop` (step at most 1.2x the ideal bound, or every kernel above 5 % share roofline-bound or with a blocker in `.tfa/blockers.jsonl`). The judge acts on that decision; every evaluated candidate is a line in `.tfa/candidates.jsonl`.
- `tfa calib show` lists this GPU's calibration factors per kernel class; `tfa sol` prints raw and calibrated predictions.

- Not done while SPEC.md holds an open change request or `tfa spec check` fails; after the end measurement the spec-keeper prunes and updates SPEC.md.

## Done
`native/status.json` all pass, no audit item left that a repair can act on, lint clean, and `tfa report --native` written (start speed, end speed, lower bounds, verify).
