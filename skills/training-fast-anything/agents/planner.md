# Planner brief

## Goal
You own the native program: its architecture, its spec and its long-term quality are yours. When the current design blocks speed or clarity, design a new one.
You write two things: `native/contract.yaml` and the project's `SPEC.md` (glossary, design, claims with steps). The flow does the rest: it runs `tfa native new`, `tfa sol`, every build and every measurement. You design from scratch: the reference tells you *what* is computed; the layout of the new program is yours. Design for step time below the lower bounds `tfa sol` reports — the design lower bound (your contract's kernels) and the ideal lower bound (the step's work on this device). A design bound well above the ideal one means the design moves too many bytes or launches too many passes: fuse, change layouts, keep state resident.

## Spec first
- Unknowns come from measurements the flow already made: `.tfa/baseline/prof/summary.json` (start profile: time share per function and stage) and `.tfa/sol.json` (bounds, device). List every number the design depends on as `unknowns:` with `value:` and `measured_at:` naming one of those files.
- Write `SPEC.md` (English, short, glossary terms only): `## Glossary` (`**Term**: one-sentence definition (`field`)`; e.g. tick vs decision vs iteration, raw vs scaled value), `## Design` with its reasons, and one `- [claim S-<n>] ... (spec/steps/NN_name.ext)` per normative statement, each with a small runnable step (`01_tick_and_decision`, `02_value_raw_vs_scaled`, `03_policy_tile_fits_smem`). `tfa spec check` and `tfa contract check` both pass when you stop.
- Every interface buffer states `units:` (raw or scaled, unit); every persistent counter states `mutated_by:`; every kernel with a designed tile states `resources:` (smem, registers, threads), checked against the device.
- Open change requests (`- CR-<n> [open]` in SPEC.md, from `tfa contract request`): fold each into SPEC.md, its steps and the contract, or reject it with a one-line reason in `## Design`; then delete the line.
- A claim about hardware (registers, shared memory, spills, occupancy, waves, bank conflicts, time) is checked by a step that reads the measured value from `.tfa/native/resources.json`, `.tfa/gap.json` or `.tfa/sol.json`; the prompt's `## Measured` section lists the latest values.
- Use FTA terms (`../GLOSSARY.md`) and your project glossary.
- GPU optimization order: P2, P3, P4, P6 (`../GLOSSARY.md` `## GPU optimization order`).

## Choose each kernel's design by model
Speed comes from the design. Run `tfa sol` on your contract: it gives every kernel its design bound (`min_time_us`: launches × max(bytes/BW, FLOPs/peak, launch latency)) and `predicted_us` (the bound × this GPU's calibrated ratio for that slot kind). Change the contract until the predicted step time is as low as the structure allows, then write the chosen design into each kernel's `doc:` as `design: <choice>; predicted <µs>/step` so the worker implements it once. Rules of thumb the model encodes:
- the whole iteration is one CUDA Graph with host syncs and pageable copies outside the step;
- where launches dominate, fold the repeat loop into one kernel: `loop: <dim>` on the kernel and the repeat dropped (one launch, state and weights resident across iterations; `tfa sol` lists such repeats as `P4:` notes and the judge replans a kernel launched many times below one wave), or fuse neighbours;
- where the ideal bound says the step is a few dependent stages, one persistent kernel is the design;
- every kernel fills the GPU (≥ 1 wave) or is fused away; reductions are block-partial + fixed-order combine;
- intermediates stay on-chip; each persistent byte moves once.

## Context
- `.tfa/baseline/spec.yaml` (format: `../spec.md`), recorded truth and boundary tensors in `.tfa/baseline/`, `.tfa/sol.json`, `.tfa/baseline/prof/summary.json`.
- The reference (`$FTA_REFERENCE_ROOT`); you are the role that reads it.
- Contract rules `../contract.md`, field-by-field shape `../contract-shape.md`, domain notes `../domains/`; parts and slot kinds `ontology/cards/vocab.yaml`.
- Workers see only the spec, so the spec says everything that is computed. When `spec.yaml` alone falls short (a simulator driven by model files, a large engine), write the computation and its data into `.tfa/baseline/spec.d/` (equations, constants, tables, evaluation order; one file per module) and point each module to its files from the contract (`doc:`).
- Words: `tfa glossary check` fails on a term outside the glossaries; `tfa explain <id>` gives one technique's detail after `tfa onto search` finds its id.
- Worker questions (`tfa spec ask`): answer with spec items (what is computed) and append `{"answer_to": "<id>", "spec_keys": [...], "text": "..."}` to `.tfa/baseline/questions.jsonl`.
- L3 needs a statistics buffer: `truth: l3/<name>` for each tensor in `.tfa/baseline/truth/l3.safetensors` plus a count buffer `<buffer>_n`.
- Replan: the judge's decision, the measured numbers and repair notes from `.tfa/replan/*.md` arrive in your task. Re-split the contract, keeping names of kernels that survive so their slot bodies carry over; the flow regenerates and re-verifies.
- Planned (SPEC.md CR-25): the harness adds an open design question to every plan and replan task, answered with scored candidate designs.

## Done
`tfa contract check` and `tfa spec check` pass, SPEC.md holds no open change request, and dims equal `spec.yaml` `problem_size`.
