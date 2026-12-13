# astroautomata/PySR analysis

- Commit a306393b1888d72fefab6c44b8ba3246a7c8fa67 / 4.3k stars / Apache-2.0 / relevance: core

## Overview
The Julia `SymbolicRegression.jl` wrapped in a Python scikit-learn interface. Island-model regularized evolution + constant BFGS optimization + simplification. The hot loops of this repository are on the Julia side; here the performance design can be read from option defaults and documentation.

## Speed claims
| Source | Value | Condition |
|---|---|---|
| benchmarks/README.md | v0.3.23: 64,000 cycles/s | 40-core node, procs=4, pop 1000, ncycles 1000, not fully occupied |
| pysr/sr.py fast_cycle | cycle 15% faster | Algorithm efficiency may drop |

In the version table, v0.3.8 dropped sharply to 7,470 and recovered to 42,000 in v0.3.15: a case where a regression was caught with the same command per version.

## Techniques
1. **Minibatch fitness + full HoF** (`batching="auto"`): N≤1000 full, <5000 128, <50000 256, above that 512. The example compares 256 rows out of 20 thousand.
2. **Island model**: populations=31; a README comment says to use at least 2 per core. Migration fraction 0.00036, HoF migration 0.0614, topn 12.
3. **Parallel modes**: serial/multithreading (default)/multiprocessing/cluster_manager (slurm, pbs, lsf, ...), heap_size_hint, worker_timeout restart. Determinism only with serial+random_state.
4. **Precision**: fp32 by default (16/64).
5. **turbo (LoopVectorization) and bumper (Bumper.jl)**: experimental evaluation acceleration.
6. **Constant-optimization frequency control**: optimize_probability 0.14, BFGS 8 iterations, 2 restarts.
7. **Early stop and budget**: early_stop_condition (Julia function), timeout_in_seconds, max_evals.
8. **Warm start**: warm_start, guesses seeds.
9. **Own HPO**: benchmarks/hyperparamopt.py uses hyperopt TPE.
10. autodiff_backend (Zygote/Mooncake/Enzyme) selection, with forward-mode/finite differences as the default.

## Verification
- Per-platform CI (Windows, mac, slurm, apptainer, docker, conda-forge), large nightly CI.

## Anti-patterns
- Benchmarks on shared nodes (occupancy not controlled).

## Use in training
For evolution/PBT-type methods: compare with minibatches and adopt with full evaluation / 2 populations per core / expensive inner optimization only probabilistically / serial for reproducible runs.

## Sources
- https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py
- https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/benchmarks/README.md
- https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/examples/automatic_batching.py
- https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/benchmarks/hyperparamopt.py
