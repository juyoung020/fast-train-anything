# FTA living spec

The one spec of FTA itself. States only what is true now; git keeps history. Terms: `skills/training-fast-anything/GLOSSARY.md`.
Every change to FTA starts here: edit the spec and its steps, then the code, then write results back.

## Glossary

FTA's own terms are in `skills/training-fast-anything/GLOSSARY.md`.

## Blocking unknowns

## Design
- Ontology search (`tfa onto search`): exact technique id / repo / path matches, then EmbeddingGemma 2 dense ranking. Dense alone ranked best on `evals/onto_search/queries.yaml` (lexical and hybrid were measured and ranked lower). Without the model or index, search returns exact matches and points to `tfa onto index`.

## Kernel slots

## Change requests

Order is the build order. Speed strategy comes before more verification: a field run passed every check and stayed at 1x.

### Phase 1: right numbers for strategy
- CR-1 [open] Stage share inside fused kernels. fta-prof rolls PC samples up per function and per source file ("x % of kernel K is in file F / function G"); ablations run as replay with recorded actions. The planner writes the contract once every blocking unknown has such a measurement.
- CR-2 [open] Compiler-measured resources feed the bound. Parse `-Xptxas -v` once (registers, stack frame, spills, smem) and use it twice: `tfa contract check` fails when declared `resources:` differ from it, and `tfa sol` adds the local-memory working set (stack frame + spills) × resident threads vs L1, giving an L2 round-trip bound. Layout guidance splits hot state from cold state.
- CR-3 [open] Tensor pipe and concurrency in the bound. `gap.rs` classifies with `tensor_pct` as well as bandwidth and FLOPs; for the contract's streams, compute waves per launch and whether concurrent kernels can be co-resident (smem, registers), and report tail effects statically.

### Phase 2: strategy in code
- CR-4 [open] Judge state machine in Rust. From the end measurement: (a) design gap = design bound vs ideal bound; above 2x the contract itself is wrong and goes to replan (fusion, layout, algorithm); (b) implementation gap = measured vs design bound, ranked by step-time share; attack the top kernels covering at least 70 % of the gap; (c) a kernel measured above 3x its design bound after one round, or two rounds under 3 % step gain, returns to the planner with the algorithm menu; (d) a prediction miss above 2x means the bound or cost model is wrong: fix the model before any repair; (e) a slowdown above 10x is a finding to diagnose (thrashing hypothesis from CR-2); (f) stop when step time is at most 1.2x the ideal bound, or every kernel above 5 % share is roofline-bound or has a logged blocker. Every candidate goes to `.tfa/candidates.jsonl` (parent, predicted, measured, decision, reason).
- CR-5 [open] Calibration memory across projects. Bound error per kernel class persists in `calib/<gpu>.json` and seeds the next project's `predicted_us`.
- CR-6 [open] The runner is a module. Host integration (streams, graphs, launch order) is a contract module with a worker; anything deferred during integration becomes a change request.
- CR-19 [open] Kernel variants decided by measurement. When the judge sends a kernel above 5 % step share back to the planner and two designs from the algorithm menu have `tfa sol` bounds within 20 % of each other, the contract gets `variants: [a, b]` for that kernel (at most two). The worker writes both in its one pass as sibling symbols, chosen at build time by host env `FTA_VARIANT=<kernel>:<variant>`. The end measurement times each passing variant in one session (variants of different kernels are independent: two builds, not 2^N); the judge keeps the faster one, logs both to the ledger, deletes the loser from contract and slots, and records the winner in calibration memory (CR-5).

### Phase 3: checks that prove they catch errors
- CR-7 [open] Mutant adequacy (`tfa verify --mutants`). After verify passes, inject faults into slot bodies (flipped sign, index ±1, dropped term, dropped sync, swapped buffers, stale RNG counter) and perturb one output by 1.5x and 10x its tolerance; report kill rate per kernel, surviving mutants, and checks that killed nothing. A spec step that exits 0 on mutated code fails `tfa spec check`. Tool portfolio policy rests on this number: a check or tool that kills no mutant the cheaper ones miss is removed. Proof tier, cheapest first: P1 exhaustive check of one-input elementwise functions over all 2^32 inputs; P2 index proof over the fixed launch space (no out-of-bounds, no write conflict, every output written once); P3 bit-exact match against a slow scalar model in reference order (`FTA_EXACT`), only where mutants survive P1, P2 and L1.
- CR-8 [open] Property cases from the reference. The contract gets `properties:` (symmetry, conserved quantities, ranges, env-order invariance, rerun determinism), written by the planner from the reference. Source: arXiv 2603.12145 §4.4 (42 runs without convergence, 5 with properties).
- CR-9 [open] Failure becomes a test, holdout stays hidden. When L2/L3 fails, the first diverging buffer and call become a new L1 case before repair; when the failure came from the locked holdout (seeds and extreme states used only in the final verify), the new case joins the holdout and repairs see only the level and kernel.
- CR-20 [open] Fix the system before the output. Before any slot repair, a failure is classified as slot bug, spec/contract gap or harness gap, with a falsifiable hypothesis citing `gap.json` / `bisect.json`. A spec/contract gap updates SPEC.md and the contract first; a harness gap opens an FTA change request (lint rule, generator, `fta-core` part, tolerance model). Each repair ledger entry names its system fix (new L1 case, contract change, rule, model fix) or `none` with a reason; a repair round whose only changes are slot bodies fails `tfa card audit` when the same failure class has already come back once.
- CR-10 [open] Contract conformance gate. Before merge, each module's declared interface (names, units raw/scaled, producer/consumer) is compared with the contract; new global symbols carry the module prefix; after build, kernel symbols and signatures are checked against the contract.
- CR-11 [open] Verify identity. One record in `native/status.json` binds the external-oracle result, the binary hash and a state checksum taken during the timed run; slot code reading run-mode flags is a lint error.
- CR-12 [open] L4 equivalence both ways. TOST instead of a one-sided check, plus cross-evaluation: train in native and evaluate in the reference, and the reverse.

### Phase 4: the spec evolves by itself
- CR-13 [open] Spec-keeper in the loop with locks. `tfa go` runs the spec-keeper after every change request, verify failure and end measurement, then `tfa spec check`, regenerate, re-verify. Locks: it cannot loosen tolerances, shrink the problem size or touch truth; every deleted claim needs a failing step or a step whose subject left the design; at most 2 change-request → replan cycles per stage; spec and contract roll back together if an L1/L2 case that passed starts failing.
- CR-14 [open] Machine-written sections. `## Kernel slots` and `## Measurements` are generated from the contract and the end measurement; the spec-keeper owns only claims and reasons.
- CR-15 [open] Forward pressure: the end report opens change requests by itself: prediction misses, surviving mutants, deferred integration decisions, measurements below a bound.
- CR-16 [open] Boundary dumps for external oracles. A small safetensors dump contract lets an existing CUDA/C++ reference write boundary tensors, so mutants, failure-to-test and properties work on native references too.
- CR-21 [open] One forge per project. `.tfa/ledger.jsonl` is the single append-only history: one line per event (round, role, module, native commit, inputs, outputs, decision, reason, hypothesis, artifact paths and hashes, session transcript path); `candidates.jsonl` and `blockers.jsonl` become entry kinds in it. Raw agent transcripts are kept at `.tfa/sessions/<role>_<key>_r<n>.jsonl`, replan notes per round under `.tfa/rounds/r<n>/`. SPEC.md stays current truth and links the ledger; SPEC.md, `spec/steps/`, the contract and the ledger are tracked in git, measurement blobs are referenced by hash.

### Standing rules
- CR-17 [open] Invariants at the boundary: they are checked once at the boundary and fail loudly; slots trust them. A static lint in `tfa native lint` flags silent clamps, fallbacks, NaN swallowing, catch-alls and redundant bounds checks inside slots.
- CR-18 [open] Repair agents get a small tool surface (shell and files). A/B gating of harness changes waits until FTA has an evaluation set of at least three projects; the set is built checkpoint-style (the spec changes between checkpoints and the program is regenerated, scored by hidden tests and slop growth), because evolving a code base is the measured weakness of models (Dex Horthy, SlopCodeBench: best model 16 % of 196 checkpoints).

## Measurements
