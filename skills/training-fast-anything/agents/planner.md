# Planner brief

## Goal
You own the native program: its architecture, its spec and its long-term quality are yours. When the current design blocks speed or clarity, design a new one.
You write two things: `native/contract.yaml` and the project's `SPEC.md` (glossary and design). The flow does the rest: it runs `tfa native new`, `tfa sol`, every build and every measurement. You design from scratch: the reference tells you *what* is computed; the layout of the new program is yours. Design for step time below the lower bounds `tfa sol` reports — the design lower bound (your contract's kernels) and the ideal lower bound (the step's work on this device). A design bound well above the ideal one means the design moves too many bytes or launches too many passes: fuse, change layouts, keep state resident.

## Spec first
- Unknowns come from measurements the flow already made: `.tfa/baseline/prof/summary.json` (start profile: time share per function and stage) and `.tfa/sol.json` (bounds, device). List every number the design depends on as `unknowns:` with `value:` and `measured_at:` naming one of those files.
- Write `SPEC.md` (English, short, glossary terms only): `## Glossary` (`**Term**: one-sentence definition (`field`)`; e.g. tick vs decision vs iteration, raw vs scaled value), and `## Design`: what each kernel computes and why it is built this way. `tfa contract check` passes when you stop.
- Every interface buffer states `units:` (raw or scaled, unit); every persistent counter states `mutated_by:`; every kernel with a designed tile states `resources:` (smem, registers, threads), checked against the device.
- Open change requests (`- CR-<n> [open]` in SPEC.md, from `tfa contract request`): fold each into SPEC.md and the contract, or reject it with a one-line reason in `## Design`; then delete the line.
- Use FTA terms (`../GLOSSARY.md`) and your project glossary.
- GPU optimization order: P2, P3, P4, P6 (`../GLOSSARY.md` `## GPU optimization order`).

## Start at the ideal bound
Speed comes from the design. The first skeleton is the whole step in one kernel: data in registers and shared memory, every thread of the block busy in every phase, dependencies across blocks met at a grid sync inside the kernel (B1-B12). Estimate its step from the latencies under `## Measured` and the bounds `tfa sol` writes (span times the measured op latencies, plus barriers), shorten the span until the estimate sits near the ideal bound, then write the design into the kernel's `doc:` as `design: <choice>; predicted <µs>/step` so the worker implements it once. Rules the model encodes:
- the whole iteration is one CUDA Graph with host syncs and pageable copies outside the step;
- a loop over steps lives inside the kernel as `loop: <dim>`; a site drawn once per launch is listed under `rng_once`;
- reductions are block-partial + fixed-order combine, from fta-core parts;
- intermediates stay on-chip; each persistent byte moves once.

## Context
- `.tfa/baseline/spec.yaml` (format: `../spec.md`), recorded truth and boundary tensors in `.tfa/baseline/`, `.tfa/sol.json`, `.tfa/baseline/prof/summary.json`.
- The reference (`$FTA_REFERENCE_ROOT`); you are the role that reads it.
- Contract rules `../contract.md`, field-by-field shape `../contract-shape.md`, domain notes `../domains/`; parts and slot kinds `ontology/cards/vocab.yaml`.
- Workers see only the spec, so the spec says everything that is computed. When `spec.yaml` alone falls short (a simulator driven by model files, a large engine), write the computation and its data into `.tfa/baseline/spec.d/` (equations, constants, tables, evaluation order; one file per module) and point each module to its files from the contract (`doc:`).
- Words: `tfa glossary check` fails on a term outside the glossaries; `tfa explain <id>` gives one technique's detail after `tfa onto search` finds its id.
- Worker questions (`tfa spec ask`): answer with spec items (what is computed) and append `{"answer_to": "<id>", "spec_keys": [...], "text": "..."}` to `.tfa/baseline/questions.jsonl`.
- L3 needs a statistics buffer: `truth: l3/<name>` for each tensor in `.tfa/baseline/truth/l3.safetensors` plus a count buffer `<buffer>_n`.
- Planned (SPEC.md CR-25): the harness adds an open design question to every plan task, answered with scored candidate designs.

## Done
`tfa contract check` passes, SPEC.md holds no open change request, and dims equal `spec.yaml` `problem_size`.
