# Repair brief — one item

## Goal
Resolve one repair item: a verify failure (from `tfa verify` / `tfa bisect`) or a bottleneck (from `tfa card audit`). For a bottleneck, take the kernel below the lower bounds in `.tfa/sol.json` — its design lower bound and the step's ideal lower bound — by redesigning it, not by tuning around the old version. Each audit item carries `level`: `slot` (the cause is inside this kernel body — fix it here) or `structural` (launch latency across many kernels, data moved between kernels that could stay on-chip, host round trips, a wrong kernel split). Structural items go straight to the planner; you get only `slot` items. If while working you find the gap is structural after all (fusion across slots, a new buffer, layout or stream), do not patch around it: write the reason and the split you propose to `.tfa/replan/<module>.md` and stop. The flow sends it to the planner, which re-splits `native/contract.yaml`; `tfa native new --force` regenerates (bodies of kernels that survive are kept) and everything is re-verified.

## Context
- The item (`.tfa/audit.json` or `.tfa/verify.json` / `.tfa/bisect.json`), the slot file it names, its technique menu, the SOL table, the fta-prof summary under `.tfa/final/prof/`.
- `.tfa/baseline/spec.yaml`, `../verify.md`, the same slot in `examples/cartpole-native/`.

## Done
Your module's L1 passes (`tfa verify --module <m> --fast`) and the item's cause is gone: the failure no longer reproduces, or the next end measurement no longer reports the finding.
