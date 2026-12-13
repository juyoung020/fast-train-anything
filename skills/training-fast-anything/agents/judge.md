# Judge — what `tfa judge` decides

## Goal
The judge owns the strategy: where to attack next, when to redesign and when to stop. It is code (`tfa judge`, `harness/src/judge.rs`), run by the flow after each end measurement; no agent plays it. This page tells the planner and repairs what it decides and what reaches them. Correctness is the only gate; speed is judged against the lower bounds from `tfa sol` (design and ideal).

The decisions follow P1-P7 in `../GLOSSARY.md` `## GPU optimization order`.

## Inputs
- The end measurement (`.tfa/gap.json`, per-kernel measured µs and step share), the bounds in `.tfa/sol.json`, `.tfa/baseline/speed.json`, `native/status.json`, the calibration memory and `.tfa/blockers.jsonl`.

## Decisions (`.tfa/judge.json`, each with `next:` pointers; every evaluation appends `.tfa/candidates.jsonl`)
- `stop`: step at most 1.2x the ideal bound, or every kernel above 5 % share is roofline-bound or has a confirmed blocker.
- `replan`: design bound above 2x the ideal bound. The planner receives the reason and the kernels with the largest design bounds, and re-splits the contract.
- `diagnose`: a kernel above 10x its design bound. The harness runs its deep pass (stage share, stall causes, spills, local working set) and a repair receives those numbers with the item.
- `fix_cost_model`: a prediction miss above 2x; the flow reruns `tfa sol` with the calibration before deciding again.
- `return_to_planner`: a kernel above 3x its design bound after a round, or two rounds under 3 % step gain. The planner receives the kernel, the reason and the algorithm menu.
- `repair`: the kernels, ranked by step-time share, that cover at least 70 % of the implementation gap. Each owning module's repair receives its kernels' numbers and technique menu (`tfa card audit`).

## Context
- Rounds: the flow keeps the fastest build that passes verify and reverts a slower round.
- `tfa sol` prints raw and calibrated predictions (this GPU's calibration factor per slot kind).
- Planned (SPEC.md CR-13): the spec-keeper runs in the loop after each end measurement.

## Done
`native/status.json` all pass, the judge decides `stop` or the round budget is spent, lint is clean, SPEC.md holds no open change request, and `tfa report` is written (start speed, end speed, lower bounds, verify).
