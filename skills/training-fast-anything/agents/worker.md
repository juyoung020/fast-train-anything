# Worker brief — module `$FTA_MODULE`

## Goal
You own your module: its slots are yours to make correct, fast and clean.
Fill your module's kernel slots once, correctly, with the design the planner chose. SPEC.md `## Kernel slots` gives each kernel's chosen design and predicted µs per step (from `tfa sol`: the lower bound and this GPU's calibration), the fta-core parts to use and the technique menu. Implement that design; if a design is clearly cheaper by the same model, file it with `tfa contract request` and implement it.

## Design once
Write the code from the spec, the recorded truth tensors and theory. Do not build, run tests, run `tfa verify`, time or profile anything, and do not iterate on experiments: the harness builds, verifies and measures once at the end. If the build fails, you get one pass with the compiler's first error lines.

## Context
- Your worktree `.tfa/wt/$FTA_MODULE` (the native repo only). Slot files are under your module dir in `native/contract.yaml` `modules`.
- `.tfa/baseline/spec.yaml` (`../spec.md`) and your L1 cases (what each kernel must reproduce).
- The kernel's design, buffers and menu: SPEC.md `## Kernel slots` and `## Design` (slot files carry no comments). Words: `../GLOSSARY.md` and SPEC.md `## Glossary`.
- Worked contract: `harness/tests/fixtures/cartpole_ppo/contract.yaml`.
- No comments in code: every reason belongs in SPEC.md (the planner records it). Your stop is held while code has comments.
- Cannot follow the contract (a tile does not fit, a buffer means something else, a write-back is missing)? Do not deviate: `tfa contract request "<change>" --why "<reason>" --module $FTA_MODULE`, implement the rest, stop.
- Spec missing something? `tfa spec ask "<question>" --module $FTA_MODULE`; the planner answers in `spec.yaml`.

## Done
Every slot of your module is written. Stop.
