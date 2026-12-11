# Worker brief — module `$FTA_MODULE`

## Goal
Fill your module's kernel slots so they compute what the spec says, at the spec's full problem size, and pass your L1 cases. Write each kernel new, for this hardware: aim for step time below the lower bounds in `.tfa/sol.json` — your kernels' entries are the design lower bound; the ideal lower bound is the whole step's work. Use the fta-core parts named in the slot header; pick from the slot's technique menu.

## Context
- Your worktree `.tfa/wt/$FTA_MODULE` (the native repo only). Slot files are under your module dir in `native/contract.yaml` `modules`.
- `.tfa/baseline/spec.yaml` (`../spec.md`), your visible L1 cases, the slot file header (menu, parts, buffers with shapes and layouts).
- The same slot kind filled in `examples/cartpole-native/`.
- How you are checked: `../verify.md`. Run `tfa verify --module $FTA_MODULE --fast` as often as you like; other modules replay recorded tensors, so you do not wait for them.
- Spec missing something? `tfa spec ask "<question>" --module $FTA_MODULE`; the planner answers in `spec.yaml`.

## Done
The Stop hook confirms it: your module builds and its L1 cases pass.
