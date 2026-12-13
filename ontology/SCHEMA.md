# Ontology schema (v0.1)

One repo = one `ontology/repos/<owner>__<repo>.yaml` + one human-readable analysis `analyses/<owner>__<repo>.md`.
`tfa build` collects techniques from repo records into `ontology/techniques/` and the index.

## Repo record

```yaml
repo: owner/name
url: https://github.com/owner/name
commit: <sha at read time, 40-hex. For a new repo `tfa onto update <url>` pins it>
# Document sources (paper, blog, manual; repo: ref/<name>) use `source_kind: doc` instead of commit, url is the document URL,
# evidence[].path is the document URL. No fake commit (0000…): tfa validate rejects it.
analyzed: 2026-12-12
domains: [rl-env]            # one or more of DOMAINS
relevance: core              # core | partial | none  (relevance to training, simulation, numerical speedup)
summary: one-line summary (English)
speed_claims:                # only numbers the repo itself published; [] if none
  - quote: "verbatim"
    source: README.md        # file path or URL
    hardware: RTX 4090
    precision: fp32          # one of PRECISION
    scale: "262K worlds"     # batch / problem size
    step_definition: "one 500 Hz physics step + one control step"
    value: 914000000
    unit: steps/s
    normalized: null         # or {value: 1.83e6, unit: "entity-sim-seconds/s", note: "914M/500"}
    caveats: []
techniques:
  - id: substeps-in-kernel   # reuse a TECHNIQUES.md id (no old ids from ALIASES.md); otherwise a new kebab-case id + new: true
    new: false
    name: substep loop inside the kernel   # implementation summary in this repo; TECHNIQUES.md owns the canonical name and category
    category: kernel-structure   # one of CATEGORIES (TECHNIQUES.md wins on conflict)
    bottlenecks: [launch-overhead, memory-roundtrip]   # from BOTTLENECKS
    evidence:
      - path: crazyflow/sim/sim.py
        symbol: build_step_fn
    excerpt: |               # at most 10 lines, optional
      ...
    effect: null             # or {claim: "87–227x", source: docs/benchmarks.md, conditions: "..."}
    pitfalls: []
    training_use: one line on how to use it in an RL training loop
verification:                # reference parity, tests, CI
  - kind: reference-parity   # one of VERIFICATION_KINDS
    path: tests/...
    desc: ...
benchmark_method: []         # measurement method (sentences)
anti_patterns:               # cautionary examples
  - desc: timing without cuda.synchronize
    evidence: envs/measure_env.py
notes: []                    # prefix estimates with "Estimate:"
```

Repos with `relevance: none` still get a record (summary + domains + one notes line on why none). Record techniques even from performance-unrelated repos (e.g. build, cache, parallel execution tools).

<!-- Generated below by `tfa build` from ontology/vocab.yaml. Edit vocab.yaml, not this section. -->

## RELEVANCE
core, partial, none

## PRECISION
fp16, bf16, fp32, fp64, mixed, int8, unknown

## VERIFICATION_KINDS
reference-parity, golden-trajectory, bit-determinism, mms, convergence-order, fuzzing, unit, ci-perf-gate, static-analysis, other

## DOMAINS
rl-env, rl-algorithm, ml-framework, physics-engine, flight-dynamics, drone, aircraft-design, aerodynamics, cfd, fem-structures, multiphysics, ode-dae, pde, optimal-control, mpc, trajectory-optimization, math-optimization, black-box-optimization, surrogate-uq, system-identification, sciml-pinn, reduced-order-model, symbolic-regression, robotics, gnc-autopilot, ground-station, radar-sensing, propulsion-thermo, battery, rocketry, hpc-scheduling, gpu-programming, compiler-dsl, visualization, docs-publishing, dev-tooling, agent-skills, reverse-engineering, cad-geometry, mesh, dataset, awesome-list, other, llm-training, llm-finetuning, llm-inference, distributed-training, gpu-kernels, ml-compiler, cpu-simd, linear-algebra-lib, quantization, profiling, data-loading, rl-system, gpu-simulation, edge-deploy, dl-optimizer, education-reference

## BOTTLENECKS
launch-overhead, host-sync, memory-bandwidth, memory-roundtrip, memory-capacity, uncoalesced-access, register-pressure, low-occupancy, branch-divergence, tail-latency, fp64-throughput, numerical-drift, recompilation, python-overhead, serialization, pcie-transfer, communication, load-imbalance, algorithmic-complexity, iteration-count, ill-conditioning, sample-efficiency, wallclock-eval-cost, correctness-risk, measurement-error, developer-time, activation-memory, optimizer-state-memory, kv-cache-memory, dataloader-stall, cache-miss, instruction-throughput, tensor-core-underuse, network-bandwidth, straggler, compute-bound, latency-bound, preprocessing-cost, postprocessing-cost, thread-oversubscription, lock-contention, gpu-idle

## CATEGORIES
- diagnose — bottleneck measurement and profiling
- kernel-structure — megakernels, thread per entity, substep fusion
- memory-layout — SoA, coalescing, caching, table interpolation, buffer preallocation
- registers-occupancy — register caps, block size, compile-time constants
- precision — FP32/FP64/mixed, FMA, approximate functions
- divergence — branch removal, masks, fixed steps, early exit
- launch-sync — CUDA Graph, sync removal, streams
- jit-compilation — jit/trace, recompilation avoidance, AOT
- vectorization — vmap, SIMD, batching
- cpu-parallel — thread pools, OpenMP, multiprocessing
- multi-device — sharding, halos, communication hiding
- training-loop — fused obs/reward, auto-reset, GPU-resident buffers, async collection
- data-pipeline — I/O, logging, checkpoints, replay
- codegen — code generation from models, templates, NVRTC, autotuning
- linear-algebra — structure exploitation, matrix-free methods, preconditioning, sparsity
- differentiation — automatic differentiation, adjoints, gradient cost
- model-reduction — surrogates, ROM, learned approximations replacing computation
- measurement — benchmarking methodology
- verification — reference parity, determinism, regression
- algo-selection — algorithm choice by problem type
- problem-structure — exploiting sparsity, separability, Riccati structure
- gradient-based — SQP, interior point, L-BFGS, gradient use
- gradient-free — CMA-ES, evolutionary, Bayesian
- multi-objective — Pareto, NSGA
- surrogate-optimization — surrogate-based optimization
- hyperparameter-optimization — HPO, training config search
- warm-start-continuation — initial-guess reuse, continuation methods
- convergence-control — stopping criteria, tolerance design
- kernel-fusion
- attention-kernels
- tensor-cores
- simd-intrinsics
- cache-blocking
- autotuning
- quantization
- sparsity
- parallelism-data
- parallelism-model
- memory-saving
- communication-overlap
- async-pipelining
- low-precision-training
- optimizer-design
- scheduling-batching
- kv-cache
- speculative-decoding
- env-vectorization
- sim-porting
- integrator-solver
- contact-collision
- gpu-residency
- thread-sync-reduction
- preprocessing-reduction
- postprocessing-reduction
