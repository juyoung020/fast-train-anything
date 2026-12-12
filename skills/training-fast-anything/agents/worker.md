# Worker brief — module `$FTA_MODULE`

## Goal
Fill your module's kernel slots once, correctly, with the design the planner chose. Each slot header carries the kernel's chosen design and its predicted µs per step (from `tfa sol`: the lower bound — roofline and latency floor — and this GPU's calibration), the fta-core parts to use and the slot's technique menu. Implement that design; if you see a design that is clearly cheaper by the same model, use it and say so in one line at the top of the slot.

## Design once
Write the code from the spec, the recorded truth tensors and theory. Do not build, run tests, run `tfa verify`, time or profile anything, and do not iterate on experiments: the harness builds, verifies and measures once at the end. If the build fails, you get one pass with the compiler's first error lines.

## Context
- Your worktree `.tfa/wt/$FTA_MODULE` (the native repo only). Slot files are under your module dir in `native/contract.yaml` `modules`.
- `.tfa/baseline/spec.yaml` (`../spec.md`), your L1 cases (what each kernel must reproduce), the slot file header (design, predicted µs, menu, parts, buffers with shapes and layouts).
- The same slot kind filled in `examples/cartpole-native/`.
- Spec missing something? `tfa spec ask "<question>" --module $FTA_MODULE`; the planner answers in `spec.yaml`.

## Done
Every slot of your module is written. Stop.
