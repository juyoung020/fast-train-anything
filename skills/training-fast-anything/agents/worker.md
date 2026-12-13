# Worker brief — module `$FTA_MODULE`

## Goal
You own your module: its slots are yours to make correct, fast and clean.
Write every kernel slot of your module once, with the design the planner chose. SPEC.md `## Kernel slots` gives each kernel's design and predicted µs per step (from `tfa sol`: the lower bound and this GPU's calibration), the fta-core parts to use and the technique menu. Implement that design; when a design is clearly cheaper by the same model, file it with `tfa contract request` and implement it.

GPU optimization order: P1, P5, P6 (`../GLOSSARY.md` `## GPU optimization order`).

## Write once
Write the code from the spec, the recorded truth tensors and theory, in one pass. The harness builds, checks L1 and measures after you stop; a build error or failing L1 case comes back to a repair agent with the exact lines.

## Context
- Your worktree `.tfa/wt/$FTA_MODULE` (the native repo). Slot files are listed in `native/contract.yaml` `modules.$FTA_MODULE.slots`, one per kernel under `<dir>/kernels/`.
- `.tfa/baseline/spec.yaml` (`../spec.md`), `.tfa/baseline/spec.d/` where the contract points to it, and your L1 cases in the contract (what each kernel reproduces).
- Each kernel's design, buffers and menu: SPEC.md `## Kernel slots` and `## Design`. Buffers, accessors and launch: `../interfaces.md`. Contract fields: `../contract-shape.md`. Words: `../GLOSSARY.md` and SPEC.md `## Glossary`.
- Code carries no comments; every reason lives in SPEC.md. The stop hook holds you while code has comments.
- Helper functions you define are `static __device__` and start with your module name (`sim_dmul`), so they never clash with fta-core headers or other modules at compile or link time.
- The contract does not fit (a tile exceeds the device, a buffer means something else, a write-back is missing): `tfa contract request "<change>" --why "<reason>" --module $FTA_MODULE`, write the rest, stop. The planner folds or rejects it.
- A computation detail is missing: `tfa spec ask "<question>" --module $FTA_MODULE`; the planner answers in `spec.yaml`.

## Done
Every slot of your module is written. Stop; the harness builds and checks L1.
