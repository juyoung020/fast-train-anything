# FTA living spec

The one spec of FTA itself. States only what is true now; git keeps history. Terms: `skills/training-fast-anything/GLOSSARY.md`.
Every change to FTA starts here: edit the spec and its steps, then the code, then write results back.

## Glossary

FTA's own terms are in `skills/training-fast-anything/GLOSSARY.md`.

## Blocking unknowns

## Design
- Stage share: `fta-prof run --mode deep` writes `stage_share` per kernel in `deep/metrics.json` ({file, function, pct, samples}, function from the source file around each sampled line) and `stage-share` report items.
- Compiler resources: `tfa native resources` compiles `native/**/*.cu` with `-Xptxas -v` into `.tfa/native/resources.json` (regs, stack, spills, smem per contract kernel); the native flow runs it after every successful build. `tfa contract check` reports `resources-measured` when declared registers or static smem differ.
- Bounds with concurrency: `tfa sol` gives per kernel `waves`, `tail_pct`, `blocks_per_sm`, `local_ws_bytes`, `l2_roundtrip_bound_us` (local working set above free L1) and `co_resident` across streams; gap rows carry `tensor_pct`, and a kernel is roofline-bound at 60 % of bandwidth, FLOPs or tensor pipe.
- Judge: `tfa judge` applies rules (f) stop at 1.2x ideal, (a) design gap above 2x → replan, (e) above 10x → diagnose, (d) prediction miss above 2x → fix the cost model, (c) above 3x after a round or two rounds under 3 % → planner with the algorithm menu, (f) stop when every kernel above 5 % share is roofline-bound or blocked (`.tfa/blockers.jsonl`), (b) repair the kernels covering 70 % of the implementation gap. Thresholds are named consts in `harness/src/judge.rs`; every evaluation appends `.tfa/candidates.jsonl`; the native flow branches on the decision.
- Calibration memory: measured/raw-predicted per slot kind is kept as a geometric mean in `<data dir>/fta/calib/<gpu>.json` (`FTA_DATA_DIR` overrides); `tfa sol` shows calibrated and raw predictions; `tfa calib show` prints it.
- Ontology search (`tfa onto search`): exact technique id / repo / path matches, then EmbeddingGemma 2 dense ranking. Dense alone ranked best on `evals/onto_search/queries.yaml` (lexical and hybrid were measured and ranked lower). Without the model or index, search returns exact matches and points to `tfa onto index`.

## Kernel slots

## Change requests

Order is the build order. Speed strategy comes before more verification: a field run passed every check and stayed at 1x.

### Phase 1: right numbers for strategy

### Phase 2: strategy in code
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
