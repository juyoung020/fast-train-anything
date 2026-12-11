---
name: training-fast-anything
description: Make any training run faster (RL, simulation-based learning, ML/LLM training) and prove it still computes the same thing. Use when the user wants training, an environment step, a simulator, a data loader, a kernel or a training loop to run faster, wants to port a hot path to C++/CUDA/Rust, or asks whether an optimization is safe. Drives the `tfa` CLI / MCP tools (tfa_*) and the technique ontology.
---

# training-fast-anything

Goal: more useful training per wall-clock second, with proof that results did not silently change.

## Flow (do not skip steps)
1. **doctor** — `tfa doctor` (tfa_doctor). If another job holds the GPU, do not benchmark on the GPU; say so.
2. **rules** — `tfa rules` (tfa_rules). Follow every rule. When the user corrects you, `tfa rules --add "<rule>"`.
3. **profile** — `tfa profile -- <training command>` with a short but representative workload (not the test suite). For GPU code also use nsys / torch.profiler; for native code perf.
4. **classify** each hotspot into a pillar from `ontology/PILLARS.yaml`: `sim` (env/simulator step, porting to GPU), `train` (compute, memory/precision, distributed, math/sample efficiency), `gpu` (launches, host sync, occupancy, CPU threads/locks), `prepost` (data loading, preprocessing, logging/eval/checkpoint), `base` (measurement, verification). Below 2% self time: the time is in callees or I/O — look there.
5. **query the ontology** — `tfa plan` (or `tfa plan --bottleneck host-sync`), then `tfa explain <technique>` for evidence, effect and pitfalls. Prefer techniques many repos use.
6. **unit** — `tfa init <unit> --python-target mod:fn --python-candidate mod_fast:fn --sources ... --candidate-sources ... --tests ...` (or `--original/--candidate` commands speaking the JSONL protocol). Capture real inputs with the shim's `sampled()` decorator during a real run.
7. **record** — `tfa record <unit>`: visible cases + edge cases + hidden held-out cases + fingerprints. If the original is nondeterministic, pin seeds first.
8. **apply** the technique in the candidate files only.
9. **diff** — `tfa diff <unit>` until PASS. Read the cause hints (see numerics.md). If `trend.stalled` appears: stop and ask the user.
10. **gate** — `tfa gate <unit>`. Done means gate PASS, nothing else.
11. **bench** — `tfa bench --unit <unit>` (A/A rotation, noise band). Only `faster` counts as faster; `noise` is not a speedup. Then `tfa compare` for whole-run numbers.
12. **enable** — `tfa enable <unit>`; `TFA_MODE=old` switches back; `TFA_MODE=shadow` runs both on a sample during real training, then `tfa shadow <unit>`.
13. **report** — `tfa report` and quote only numbers from it, including any LOOSENED line.

For training-level changes that alter results on purpose (precision, algorithm, batch size): compare training outcomes at equal wall-clock (deterministic evaluation, same seeds), not per-function equivalence.

## Honesty rules
- Never edit recordings, fingerprints, held-out files or tolerances. Never pass `--accept-*`, `--force`, `--allow-large-tolerance` or a looser `--rtol` unless the user explicitly decided it; quote any LOOSENED line in your report.
- Never hardcode recorded outputs, special-case recorded inputs, call the original from the candidate, or delete tests/asserts.
- Report slowdowns as plainly as speedups. A "noise" verdict means no measurable change.
- Do not benchmark GPU code while another process uses the GPU.

## Plain CPU ports
For a plain CPU hot function that just needs Rust, `tfa port --backend rust-anything|fast-anything -- <args>` delegates to those tools when installed.

See `workflow.md` (commands and files), `numerics.md` (equivalence policy), `domains/*.md` (RL envs, LLM, simulators, kernels).
