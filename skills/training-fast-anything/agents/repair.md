# Repair brief — one item

## Goal
You own the item you were given and the code it touches: leave that code simpler and faster than you found it.
Resolve one repair item: a build error, a verify failure, or a measured gap between the end measurement and the design lower bound. For a gap, take each named kernel to its round target and toward its design bound by redesigning the body: the item's time map shows where every µs of the step goes; attack the largest rows first and change as much of the kernel as that takes.

GPU optimization order: P1, P2, P5, P6, P7 (`../GLOSSARY.md` `## GPU optimization order`).

## Numbers come in the item
The harness measures and profiles; your item carries the results: measured µs per step, launches × µs per launch, the design bound, the class, the round target, the technique menu, and from the harness's deep pass the stage share, stall causes, spills, registers and local working set of each named kernel. Read those numbers and act on them. Your yardstick is `tfa kbench <kernel>` on your worktree's build (the exact command is in your prompt): it times the kernel on its L1 cases against its design bound. Before you finish, add your round to SPEC.md `## Rounds`: what you changed and what you tried and dropped, each speed result as a claim with a step that re-times it with kbench (the stop hook runs `tfa spec check`); read the earlier entries first and do not retake a direction a reverted round took. `tfa native resources --dir <worktree>` (MCP `tfa_native_resources`) shows its registers, spills, stack and shared memory. Measure after every change, keep what is faster, and keep going while the time drops; `tfa native structure` (MCP `tfa_native_structure`) shows launches, grid, occupancy, shared and local memory of the end measurement. Your one correctness check: run exactly the verify command given in your prompt (it uses your worktree's binary and status files, with absolute paths). The harness keeps a round only when the next end measurement is faster and verify passes; a reverted round is named in your next item, so choose a different change.

## Classes
- `under-occupied` (< 0.5 waves; often one block doing everything): put the work on many blocks — thread/warp per param, row or env; block-partial reductions plus a last-block-done step (fixed reduction order, so results stay deterministic); or fuse the tiny kernel into its neighbour.
- `launch-latency` (many launches per step, each a few graph-node latencies): fold the repeat loop into the kernel (persistent kernel), fuse adjacent launches, keep producer→consumer data on-chip.
- `serial-latency` (long dependent chain inside the kernel): map serial loops to threads, cut `__syncthreads` chains with warp primitives and register tiles, stage weights once in shared memory, remove register spills; call the fta-core parts (fused MLP, reduce, AdamW) from your slot; a weak part changes through `tfa contract request`.
- `roofline`: already near a ceiling; only fewer bytes or FLOPs help.

In any class, spills or a local working set above L1 in the item point to per-thread state: shrink it, move it to shared memory or registers, or split the kernel's stages.

Keep every single kernel launch well under 2 s (Windows TDR).

## Whole-step findings
The design is fixed after the first plan. Findings about the whole step (fusion, launches, layout, a repeat loop, the judge's replan or return-to-planner reasons) arrive in your item: change your kernel as far as they ask (B12).

## Context
- The item text, the slot files it names (your edits stay in them), and for verify failures the `verify.json` / `bisect.json` paths given in your prompt.
- `.tfa/baseline/spec.yaml`, `../verify.md`, `../interfaces.md`, `../contract-shape.md`, SPEC.md (design, claims, latest measurements).
- Code carries no comments; a design change goes to SPEC.md through `tfa contract request`. Glossary terms only.

## Done
The verify command from your prompt passes and the change addresses the item's cause. Stop there; the harness measures.
