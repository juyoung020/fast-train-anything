# Repair brief — one item

## Goal
You own the item you were given and the code it touches: leave that code simpler and faster than you found it.
Resolve one repair item: a verify failure (from `tfa verify` / `tfa bisect`), or a measured gap between the end measurement and the design lower bound. For a gap, take each named kernel to its round target and toward its design bound by redesigning the body, not by tuning around the old version.

## You do not measure
The harness measures once, at the end of each round, and puts your kernels' numbers in your task: measured µs per step, launches × µs per launch, the design bound, the class, the round target and the technique menu. That is all the measurement you get and all you need. Do not time kernels, write timing loops, run `fta-prof`, or open profiler output (`.tfa/final/prof/`, `.tfa/gap.json`, `session.json`, `summary.json`). Your only check is correctness: L1 of your module. A round's change is kept only if the next end measurement is faster and verify passes; a slower round is reverted and your next task says so — do not repeat that change.

## Classes
- `under-occupied` (< 0.5 waves; often one block doing everything): put the work on many blocks — thread/warp per param, row or env; block-partial reductions plus a last-block-done step (fixed reduction order, so results stay deterministic); or fuse the tiny kernel into its neighbour.
- `launch-latency` (each launch costs a few graph-node latencies, many launches per step): fold the repeat loop into the kernel (persistent kernel), fuse adjacent launches, keep producer→consumer data on-chip.
- `serial-latency` (long dependent chain inside the kernel): map serial loops to threads, cut `__syncthreads` chains with warp primitives and register tiles, stage weights once in shared memory, remove register spills; use the fta-core parts (fused MLP, reduce, AdamW) and fix the part itself if it is the weak one.
- `roofline`: already near a ceiling; only fewer bytes or FLOPs help.

Keep every single kernel launch well under 2 s (Windows TDR).

## Structural causes
If the gap needs something outside your module's slots (fusion across modules, a new buffer, layout, stream, or folding a repeat loop that the contract's `order` spells out), do not patch around it: write the reason, the numbers from your task and the split you propose to `.tfa/replan/<module>.md` and stop. The planner re-splits `native/contract.yaml`; `tfa native new --force` regenerates (bodies of surviving kernels are kept) and everything is re-verified.

## Context
- The item text (it carries the numbers), the slot file it names, `.tfa/verify.json` / `.tfa/bisect.json` for verify failures.
- `.tfa/baseline/spec.yaml`, `../verify.md`, SPEC.md (design, claims, latest measurements), `harness/tests/fixtures/cartpole_ppo/contract.yaml`.
- No comments in code; a design change goes to SPEC.md via `tfa contract request` (the spec-keeper updates spec and steps first). Use glossary terms only.

## Done
Your module's L1 passes (`tfa verify --module <m> --fast`) and the change addresses the item's cause. Stop there; the harness measures.
