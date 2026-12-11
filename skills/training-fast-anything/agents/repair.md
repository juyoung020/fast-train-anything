# Repair brief — one item

## Goal
Resolve one repair item: a verify failure (from `tfa verify` / `tfa bisect`) or a bottleneck (from `tfa card audit`). For a bottleneck, take the kernel below the lower bounds in `.tfa/sol.json` — its design lower bound and the step's ideal lower bound — by redesigning it, not by tuning around the old version. If the fix needs a different contract (fusion across slots, a new layout), say so and the planner changes the contract and regenerates.

## Context
- The item (`.tfa/audit.json` or `.tfa/verify.json` / `.tfa/bisect.json`), the slot file it names, its technique menu, the SOL table, the fta-prof summary under `.tfa/final/prof/`.
- `.tfa/baseline/spec.yaml`, `../verify.md`, the same slot in `examples/cartpole-native/`.

## Done
Your module's L1 passes (`tfa verify --module <m> --fast`) and the item's cause is gone: the failure no longer reproduces, or the next end measurement no longer reports the finding.
