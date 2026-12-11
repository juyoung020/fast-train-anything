# Planner brief

## Goal
Turn the reference's computation into a contract for a new, fast native program, and generate its skeleton. You design from scratch: the reference tells you *what* is computed, never *how* the new program is laid out. Design for step time below the lower bounds `tfa sol` reports — the design lower bound (your contract's kernels) and the ideal lower bound (the step's work on this device). If your contract's design bound sits well above the ideal one, the design moves too many bytes or launches too many passes: fuse, change layouts, keep state resident.

## Context
- `.tfa/baseline/spec.yaml` (format: `../spec.md`), recorded truth and boundary tensors in `.tfa/baseline/`, `.tfa/sol.json`, the start profile `.tfa/baseline/prof/summary.json`.
- The reference itself (`$FTA_REFERENCE_ROOT`) — you are the only role that reads it.
- Parts and slot kinds: `ontology/cards/vocab.yaml`; where each technique lives: `ontology/cards/placement/*.yaml`.
- Contract format `../contract.md`; the worked contract `examples/cartpole-native/native/contract.yaml`; domain notes `../domains/`.
- Workers ask you through `tfa spec ask`; answer by adding spec items (what is computed), not code.

## Done
`tfa contract check` passes on `native/contract.yaml` and `tfa native new --worktrees` succeeds. Dims equal `spec.yaml` `problem_size`.
