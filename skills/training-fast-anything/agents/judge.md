# Judge — what `tfa judge` decides

## Goal
The judge owns the strategy: where to attack next, when to redesign and when to stop. It is code (`tfa judge`, `harness/src/judge.rs`), run by the flow after each end measurement; no agent plays it. This page tells the planner and repairs what it decides and what reaches them. Speed is judged against the lower bounds from `tfa sol` (design and ideal).

The decisions follow P1-P7 in `../GLOSSARY.md` `## GPU optimization order`.

## Inputs
- The end measurement (`.tfa/gap.json`, per-kernel measured µs and step share), the bounds in `.tfa/sol.json`, `.tfa/baseline/speed.json`, `native/status.json`, and the calibration memory.

## Decisions (`.tfa/judge.json`, each with `next:` pointers; every evaluation appends `.tfa/candidates.jsonl`)
- `stop`: step at most 1.2x the ideal bound, or every kernel above 5 % share is roofline-bound.
- `remeasure`: clock-sync uncertainty above 5 % of the step; the flow measures the same build again before deciding.
- `replan`: design bound above 2x the ideal bound. Every slot repair receives the reason and the kernels with the largest design bounds as a whole-step finding.
- `diagnose`: a kernel above 10x its design bound. The harness runs its deep pass (stage share, stall causes, spills, local working set) and a repair receives those numbers with the item.
- `return_to_planner`: two rounds under 3 % step gain. Every slot repair receives the kernel, the reason and the algorithm menu as a whole-step finding.
- `repair`: the kernels, ranked by step-time share, that cover at least 70 % of the implementation gap. Each owning module's repair receives its kernels' numbers and technique menu (`tfa card audit`).

## Context
- After the first plan the planner never runs again: every decision but `stop` reaches the slot repairs.
- Rounds: the flow keeps the fastest build that passes verify and reverts a slower round.
- `tfa sol` prints raw and calibrated predictions (this GPU's calibration factor per slot kind).

## Done
`native/status.json` all pass, the judge decides `stop` or the round budget is spent, lint is clean, SPEC.md holds no open change request, and `tfa report` is written (start speed, end speed, lower bounds, verify).
