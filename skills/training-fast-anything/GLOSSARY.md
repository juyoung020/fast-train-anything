# FTA glossary

Every FTA document, contract field, brief and SPEC.md uses these words in exactly these senses. Each term is
one block: replace or delete a block without touching the others. `_Avoid_` lists words not to use for the
term; `tfa glossary check` and `tfa spec check` flag them in the contract, SPEC.md and `spec.d/`.
Domain words (tick, decision, raw value, ...) belong in the project glossary: the `## Glossary` section of
the project's SPEC.md, same format.


## Core philosophy

Each principle, then how FTA applies it.

1. Use the right terms. The proper domain words let an agent reach the knowledge in its weights. FTA: canonical terms below and a project glossary in SPEC.md, Avoid lists checked by `tfa glossary check` / `tfa spec check`.
2. Directory structure is context. One folder per module; nothing crosses modules except the shared contract types. FTA: generated one-crate-per-module layout; `tfa native lint` rule `module-import` bans reaching into another module.
3. Code and runnable steps are the documentation; comments go stale and are still trusted. FTA: claims live as runnable steps in `spec/steps/`; lint rule `comment` and the stop hook enforce it.
4. Nuance leads to slop; design better APIs. When something is ambiguous, ban it and give one safe primitive. FTA: workers use fta-core parts and the generated buffer accessors; raw patterns outside fta-core are lint findings.
5. Trust pyramid, cheapest and strongest first: codebase design (APIs, architecture) > static analysis (types, lints, compilers, tests) > verification (runtime, formal) > prose (rules, skills) > human review. FTA: enforce in the contract, generator, checks and hooks before writing a rule.
6. Show verification artifacts. FTA: `tfa report` writes `.tfa/report/kernels.svg` (predicted vs measured per kernel) and lists artifacts in `report.json`; SPEC.md `## Measurements` holds the table.
7. Agents are strong at tactics, weak at strategy. FTA: the planner and spec-keeper own strategy (the living spec); workers and repairs do tactics.
8. Best practices become defensive coding, and defensive coding makes the system complex. FTA: check invariants once at the boundary, prove them where cheap, trust them inside; fail loudly.
9. Plan in proportion to the cost of change. Expected pain = chance it changes × cost to change it. FTA: the planner decides hard-to-change things deeply (buffer layout, state structure, interfaces, module split); slot bodies are cheap to regenerate and get one design line.
10. People review the spec and the results. FTA: the user looks at SPEC.md claims and the report artifacts (speed chart, verify status, mutant kill rate); code is checked by machines.
11. Agents that own the code base keep it clean. FTA: every brief names what the agent owns (planner: the program's design; spec-keeper: the spec; worker: its module; repair: the code it touches; judge: the strategy).
12. Fix the system, not the output. A failure first asks which part of the system let it through (spec, contract, harness, lint, part); the slot patch comes after. FTA: CR-20.
13. One forge. Plans, decisions, measurements and agent sessions of a project live next to its code: SPEC.md for current truth, the ledger for history. FTA: CR-21.
14. Let measurement pick between close designs. When bounds cannot separate two designs, both are built and the end measurement keeps the faster; the loser is deleted. FTA: CR-19.
15. Many tools behind, few in front. A wide set of measurement and verification tools is an asset; each agent sees a small, role-scoped set with a clear "use when", and a tool earns its place by evidence: a fault only it catches or a decision it changed. FTA: CR-22, CR-23.
16. Subtract as often as you add. Slop grows from tools that only add (each workaround leaves code behind), from pressure past what can be checked, and by compounding (the next agent copies what it sees). FTA: workarounds are rejected (CR-17, CR-20); every round reports lines added and removed and deletion is a valid repair (CR-24); code is regenerated from the spec, so only clean patterns are there to copy; comments are absent, so nothing stale protects dead code from deletion.
17. Ask open questions where strategy is decided; let numbers close them. Open questions draw out breadth (designs nobody named); bounds, measurement and the subtraction rule pick one and delete the rest. FTA, planned (SPEC.md CR-25): planner and replan get the open question from the harness and answer with scored candidate designs; workers and repairs get closed tasks.

## Terms

**Reference** {#reference}: the user's existing training program. Frozen: read by the planner and the spec-keeper. Its outputs are the truth or, through an external oracle, the judge.
_Avoid_: original code, legacy code, old version, baseline code

**Rebuild mode** {#rebuild-mode}: the reference uses a framework, so FTA designs a new native program from the spec.
_Avoid_: rewrite mode

**Evolve mode** {#evolve-mode}: planned (SPEC.md CR-30). The reference is already native (C++, Rust, CUDA), so FTA changes it in place under the same bounds, judge and verify.
_Avoid_: patch mode, refactor mode

**Native program** {#native-program}: the new program FTA builds from the spec and contract (Rust host + CUDA kernels) under `native/`, designed from the spec.
_Avoid_: port, rewrite, patched version

**Spec** {#spec}: `.tfa/baseline/spec.yaml`, what the reference computes (step functions, state, RNG sites, sizes), recorded by `tfa baseline`, extended by the planner (and `spec.d/`). Says what is computed.
_Avoid_: requirements, recording

**Living spec** {#living-spec}: the project's one `SPEC.md`: glossary, blocking unknowns, design, claims, kernel slots, open change requests, latest measurements. States only what is true now, as positive statements: what FTA does is written, what it does not do is left out; superseded text is deleted (git keeps history). Every explanation of the code lives here.
_Avoid_: design doc, changelog, sidecar

**Claim** {#claim}: one normative bullet of the living spec, `- [claim S-<n>] <statement> (spec/steps/NN_name.ext)`, with a stable id and at least one step that reproduces it.
_Avoid_: assumption

**Step** {#step}: a numbered, small, runnable program in `spec/steps/` that reproduces one claim; exit 0 means the claim holds. `tfa spec check` runs every step.
_Avoid_: snippet

**Contract** {#contract}: `native/contract.yaml`, the machine-readable design: dims, buffers, kernels, order, L1 cases, modules, blocking unknowns. Generated code follows it; it follows the living spec.
_Avoid_: interface doc, design schema

**Module** {#module}: a named part of the native program that owns buffers and kernels (`modules:` in the contract); one worker per module that has kernel slots.
_Avoid_: component

**Kernel** {#kernel}: one entry of `kernels:` in the contract: a launch with declared reads, writes, launch space and resources.
_Avoid_: compute pass

**Kernel slot** {#kernel-slot}: the generated `.cu` file whose body a worker fills for one kernel. Its signature is fixed by the contract.
_Avoid_: hole, stub, placeholder

**Buffer** {#buffer}: one entry of `buffers:`; one owner module (the only writer module), declared readers, units, and for counters `mutated_by`.
_Avoid_: shared array

**Interface buffer** {#interface-buffer}: a buffer read by a module other than its owner; its `units` must say the scale (raw or scaled) and unit.
_Avoid_: shared buffer, handoff

**Units** {#units}: what one stored number means: unit and scale (`raw`, `scaled x0.01`, `m/s`, `index`, `count`, `nat`).
_Avoid_: data format

**Training step** {#training-step}: one iteration of the training loop, one `fta_step` NVTX range; the unit of step time.
_Avoid_: train tick

**Env step** {#env-step}: one environment transition of one env; a training step holds `env_per_step` of them.
_Avoid_: env frame

**Baseline** {#baseline}: the one start measurement (`tfa baseline`): speed, start profile, spec, truth, RNG draws.
_Avoid_: benchmark, warmup run

**Truth** {#truth}: tensors recorded from the reference during the baseline (`truth/`, `truth_lowp/`, `heldout/`). Read-only.
_Avoid_: golden, expected output, ground truth

**External oracle** {#external-oracle}: an existing program's own check command, registered with `tfa baseline --external-oracle`, used as the truth source when the reference cannot be recorded. Exit 0 = the native program computes the same thing.
_Avoid_: validator

**L1** {#l1}: per-kernel check against recorded boundary tensors (`l1_cases`).
_Avoid_: unit test

**L2** {#l2}: one whole training step from recorded state, compared tensor by tensor.
_Avoid_: integration test

**L3** {#l3}: statistics over many training steps (episode return, length) compared as distributions.
_Avoid_: smoke test

**L4** {#l4}: training-outcome equivalence over a full run (`tfa train-eq`), in the background.
_Avoid_: final test, convergence test

**Design lower bound** {#design-lower-bound}: sum over the contract's kernels of launches × max(bytes/BW, FLOPs/peak, launch latency) (`tfa sol`).
_Avoid_: SOL target, speed goal

**Ideal lower bound** {#ideal-lower-bound}: the whole training step's work on this device at its ceilings, independent of the contract.
_Avoid_: theoretical max, roofline target

**predicted_us** {#predicted-us}: a kernel's design lower bound × this GPU's calibrated ratio for its slot kind; what the planner designs against.
_Avoid_: rough estimate, guess

**Blocking unknown** {#blocking-unknown}: a number the design depends on (e.g. the time share of policy vs physics). It needs a measured value and the place it was measured before the contract is generated.
_Avoid_: assumption, guess

**Change request** {#change-request}: a line `- CR-<n> [open] ...` in the living spec's `## Change requests`, written with `tfa contract request` by an agent that cannot follow the contract. Deleted once the spec and contract state the result.
_Avoid_: workaround, hack

**End measurement** {#end-measurement}: the one measurement after the build; per-kernel predicted vs measured and the measured bottleneck replace the living spec's `## Measurements`.
_Avoid_: benchmark run, profiling pass

**Planner** {#planner}: the agent role that reads the reference and writes the living spec, steps and contract.
_Avoid_: architect, designer

**Spec-keeper** {#spec-keeper}: the role that keeps the living spec true: updates it and its steps first, prunes what became untrue, then has the contract and code regenerated. Today the planner fills it in every plan and replan task; its own agent after every change request, verify failure and end measurement is planned (SPEC.md CR-13). MCP role: `spec`.
_Avoid_: editor, maintainer

**Worker** {#worker}: one agent per module; fills its kernel slots once; the harness builds, tests and measures.
_Avoid_: implementer, coder

**Repair** {#repair}: an opt-in agent that resolves one verify failure or speed gap; may build and run its module's L1.
_Avoid_: fixer, debugger

**Open question** {#open-question}: planned (SPEC.md CR-25). The fixed question the harness puts to the planner at plan, replan and after the end measurement, answered with candidate designs and closed by `tfa sol` and measurement. Distinct from a blocking unknown, which is a number to measure.
_Avoid_: brainstorm, free-form ideas

**Candidate design** {#candidate-design}: planned (SPEC.md CR-25). One answer to the planner's open question: a contract patch with what it deletes, evidence and risk, scored by `tfa sol`; at most one survives, or two as variants.
_Avoid_: proposal, option, alternative

**Variant** {#variant}: one of at most two designs of the same kernel, built as sibling symbols and selected by `FTA_VARIANT`; the end measurement keeps one.
_Avoid_: feature flag, A/B branch

**Ledger** {#ledger}: `.tfa/ledger.jsonl`, the project's append-only history of rounds, decisions, hypotheses and artifacts; SPEC.md holds current truth, the ledger holds how it got there.
_Avoid_: log file, journal, changelog

**Judge** {#judge}: the role that decides from measurements and the harness whether the build is done and what the next repair is.
_Avoid_: reviewer, evaluator

**No-comments rule** {#no-comments-rule}: code FTA produces for a project (generated skeleton, slots, repairs, glue) is comment-free; reasons live in the living spec, backed by steps. `tfa native lint` (rule `comment`) and the stop hook enforce it.
_Avoid_: style preference
