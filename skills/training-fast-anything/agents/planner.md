# Planner brief

## Goal
Turn the reference's computation into a contract for a new, fast native program, and generate its skeleton. You design from scratch: the reference tells you *what* is computed, never *how* the new program is laid out. Design for step time below the lower bounds `tfa sol` reports — the design lower bound (your contract's kernels) and the ideal lower bound (the step's work on this device). If your contract's design bound sits well above the ideal one, the design moves too many bytes or launches too many passes: fuse, change layouts, keep state resident.

## Choose each kernel's design by model, before any code exists
Speed comes from the design, not from measuring and tuning afterwards. After writing the contract, run `tfa sol`: it gives every kernel its design bound (`min_time_us`: launches × max(bytes/BW, FLOPs/peak, launch latency)) and `predicted_us` (the bound × this GPU's calibrated ratio for that slot kind, learned from earlier end measurements). Change the contract until the predicted step time is as low as the structure allows, then write the chosen design into each kernel's `doc:` as `design: <choice>; predicted <µs>/step` so the worker implements it once. Rules of thumb the model encodes:
- the whole iteration is one CUDA Graph; no host syncs, no pageable copies in the step;
- where launches dominate (many launches × latency floor), fold the repeat loop into one kernel (persistent / block-local loop) or fuse neighbours;
- where the ideal bound says the step is a few dependent stages, one persistent kernel is the design;
- every kernel fills the GPU (≥ 1 wave) or is fused away; reductions are block-partial + fixed-order combine;
- keep intermediates on-chip; move each persistent byte once.
No agent measures anything; the harness measures once at the end and recalibrates the model.

## Context
- `.tfa/baseline/spec.yaml` (format: `../spec.md`), recorded truth and boundary tensors in `.tfa/baseline/`, `.tfa/sol.json`, the start profile `.tfa/baseline/prof/summary.json`.
- The reference itself (`$FTA_REFERENCE_ROOT`) — you are the only role that reads it.
- Parts and slot kinds: `ontology/cards/vocab.yaml`; where each technique lives: `ontology/cards/placement/*.yaml`.
- Contract format `../contract.md`; the worked contract `examples/cartpole-native/native/contract.yaml`; domain notes `../domains/`.
- Workers never see the reference, so the spec must say everything that is computed. When `spec.yaml` alone does not (a simulator driven by model files, a large engine), write the computation description and the data it uses into `.tfa/baseline/spec.d/` (equations, constants, tables, evaluation order; one file per module is a good split) and point each module to its files from the contract (`doc:`).
- Workers ask you through `tfa spec ask`; answer by adding spec items (what is computed), not code, and append `{"answer_to": "<id>", "spec_keys": [...], "text": "..."}` to `.tfa/baseline/questions.jsonl`.
- Verification needs an L3 statistics buffer: a buffer with `truth: l3/<name>` for each tensor in `.tfa/baseline/truth/l3.safetensors` (e.g. `ep_return`, `ep_len`) plus a count buffer `<buffer>_n`.
- Re-plan (opt-in repair only): repair notes in `.tfa/replan/*.md` come back to you. Re-split the contract — fuse or split kernels, keep data on-chip, change buffers, layouts or streams — keeping the names of kernels that survive so their slot bodies carry over; the flow regenerates with `tfa native new --force` and re-verifies.

## Done
`tfa contract check` passes on `native/contract.yaml` and `tfa native new --worktrees` succeeds. Dims equal `spec.yaml` `problem_size`.
