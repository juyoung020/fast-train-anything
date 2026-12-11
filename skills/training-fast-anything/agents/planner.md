# Planner brief

## Goal
Turn the reference's computation into a contract for a new, fast native program, and generate its skeleton. You design from scratch: the reference tells you *what* is computed, never *how* the new program is laid out. Design for step time below the lower bounds `tfa sol` reports — the design lower bound (your contract's kernels) and the ideal lower bound (the step's work on this device). If your contract's design bound sits well above the ideal one, the design moves too many bytes or launches too many passes: fuse, change layouts, keep state resident.

## Context
- `.tfa/baseline/spec.yaml` (format: `../spec.md`), recorded truth and boundary tensors in `.tfa/baseline/`, `.tfa/sol.json`, the start profile `.tfa/baseline/prof/summary.json`.
- The reference itself (`$FTA_REFERENCE_ROOT`) — you are the only role that reads it.
- Parts and slot kinds: `ontology/cards/vocab.yaml`; where each technique lives: `ontology/cards/placement/*.yaml`.
- Contract format `../contract.md`; the worked contract `examples/cartpole-native/native/contract.yaml`; domain notes `../domains/`.
- Workers ask you through `tfa spec ask`; answer by adding spec items (what is computed), not code, and append `{"answer_to": "<id>", "spec_keys": [...], "text": "..."}` to `.tfa/baseline/questions.jsonl`.
- Verification needs an L3 statistics buffer: a buffer with `truth: l3/<name>` for each tensor in `.tfa/baseline/truth/l3.safetensors` (e.g. `ep_return`, `ep_len`) plus a count buffer `<buffer>_n`.
- Re-plan: after an end measurement, `structural` audit items (`.tfa/audit.json` `level`) and repair notes in `.tfa/replan/*.md` come back to you. Re-split the contract — fuse or split kernels, keep data on-chip, change buffers, layouts or streams — keeping the names of kernels that survive so their slot bodies carry over; the flow regenerates with `tfa native new --force` and re-verifies.

## Done
`tfa contract check` passes on `native/contract.yaml` and `tfa native new --worktrees` succeeds. Dims equal `spec.yaml` `problem_size`.
