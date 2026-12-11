---
name: training-fast-anything
description: Make any training run (RL, simulation-based learning) dramatically faster by redesigning it from scratch as a native program — Rust host + CUDA C++ kernels, physics engine included — and proving it still computes the same thing. Use when the user wants training, an environment step, a simulator or a training loop to run faster, or says "make this training fast". Drives the `tfa` CLI / MCP tools (tfa_*), the `fta-prof` profiler and the technique ontology.
---

# training-fast-anything

## Principles — read first

- **This is a from-scratch redesign skill.** The user's training code is the *reference*: it tells you what is computed and what the right answers are. You do not edit it, port it line by line, or wrap it. You design a new native program — Rust host, CUDA C++ kernels, everything rewritten including the simulator/physics — that computes the same thing as fast as the hardware allows.
- **You and every agent you launch are capable, trusted engineers.** Briefs give a goal, the context, and a definition of done. How to get there is the engineer's call.
- **Correctness proof is the gate.** Done means L1–L3 verification passes (L4 training-outcome equivalence keeps running in the background). Speed is measured once at the start and once at the end and reported honestly — speedup, % of speed-of-light (SOL), measurement confidence. There is no fixed speed target; SOL and profiler findings tell you where headroom is left.
- **Two things are out of bounds:**
  1. **Lowering the scope** — shrinking to a "minimal" or "simplified" version; skipping techniques on your module card without an applicability reason; falling back to or wrapping the reference, a framework (PyTorch/JAX/TF) or an external engine (MuJoCo, Isaac, Box2D, Brax), including spawning Python; leaving stubs, `unimplemented!`, `TODO` or fallback paths; deferring work to "later"/"follow-up"/"v2"; verifying on a smaller problem than the reference (fewer envs, smaller net, shorter horizon); loosening tolerances.
  2. **Patching instead of redesigning** — transcribing the reference structure: Python loops translated into Rust loops, one kernel per framework op, a CPU-driven step loop. The new design starts from the native defaults in `native.md`: GPU-resident state, SoA layout, the whole step in one CUDA Graph, fused kernels, zero host syncs and zero allocations in the loop.
- Three mechanical checks guard exactly these two things: `tfa card check` (every technique on the module card is recorded as applied with a code location, or not applicable with a condition), `tfa native lint` (no reference/framework dependence, no stub/simplified/fallback markers), `tfa card audit` (a final-profile bottleneck pointing at a technique marked not applicable or missing becomes a repair item).
- No questions to the user. No design-approval step.

## Flow

1. **doctor + facts** — `tfa doctor`, then `tfa facts` after the contract exists. Without a GPU or nvcc, continue on the CPU path and report what could not be measured.
2. **baseline (the one start measurement)** — `tfa baseline --entry "<training command>"`. One `fta-prof` profile run of the reference records, in the same execution: speed and bottlenecks, the computation spec (`spec.yaml`: state, RNG sites, step functions, hyperparameters), truth outputs for the first K steps, and every RNG draw (for replay into the native build).
3. **sol** — `tfa sol`: per-step FLOPs/bytes and the hardware bound.
4. **design** — write `native/contract.yaml`: kernels, order, buffers (shape, dtype, layout, owner), streams/events, flags with technique ids, L1 cases, module file ownership. `tfa contract check`. Consult the ontology (`tfa plan`, `tfa explain <id>`) and the module cards (`tfa card <module>`; modules are the pillars of the step: sim, obs, policy, algo, runner, datapath, verify).
5. **generate** — `tfa native new`, `tfa card init <module>` for all seven.
6. **build, seven modules in parallel** — launch one module agent per module with `agents/module-agent.md`. Each owns only its files. Done for a module: its L1 tests pass, `tfa card check <module>` passes, `tfa native lint` reports nothing in its files.
7. **final (the one end measurement)** — `cargo build --release`, then `fta-prof run --contract native/contract.yaml --mode deep … -- native/run --fta-final`: the same run writes verification outputs (injected RNG, deterministic mode) and then measures the training loop.
8. **judge** — `tfa verify --layers L1,L2,L3` (the gate: record vs. native, per-dtype tolerances, diff reports name the first mismatching buffer/step/RNG site), `tfa card audit`, `tfa native lint`.
9. **repair, only on failure** — verify failure → `tfa bisect` isolates the optimization flag → repair agent for that module. Audit items → repair agents for the owning modules, in parallel. Re-run step 7. Always keep the fastest build that passes verification.
10. **train-eq** — `tfa train-eq --background` (L4).
11. **report** — `tfa report --native`: start vs. end speed, % SOL per kernel, verification results, applied/not-applicable counts per module, build and run instructions. Quote only numbers from it. Report slowdowns as plainly as speedups.

## Honesty rules
- Never edit recordings, truth files, RNG records or tolerances.
- Never hardcode recorded outputs, special-case recorded inputs, or read truth outside the verification phase.
- A benchmark is the measured number; `confidence: low` or `shared-gpu` is stated in the report.

See `workflow.md` (commands and files), `native.md` (design defaults), `cards.md` (records and checks), `verify.md` (L1–L4), `numerics.md` (tolerances), `domains/*.md`.
