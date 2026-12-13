# facebookresearch/spdl analysis

Commit 84fdf21ea03aa687436f824571b9555684502374 · relevance core

## Overview
Meta's data-loading library + optimization methodology documents. The best material in this area from the viewpoint of threads, locks, memory and CPU headroom.

## Speed claims
| Item | Shared pool | Dedicated pool |
|---|---|---|
| Loader A epoch | 2,444 s | 2,229 s (−9.6%) |
| Loader A transform faults/row | 152.5 | 90.3 |
| Loader B peak anonymous memory | 751 GiB | 583 GiB |

## Techniques
1. **Per-stage concurrency (per-stage-concurrency-pipeline)**: from a whole pipeline per process to per-stage thread concurrency, with batching at the end.
2. **Dedicated thread pool (dedicated-stage-thread-pool)** + **understanding jemalloc arenas**: with a shared pool the next batch is allocated in a different thread (a different arena), causing new page faults. Allocations above 8MiB are returned immediately to the arena.
3. **CPU 40% cap (cpu-headroom-noisy-neighbour)**: when the CPU is busy, GPU kernel launches are delayed.
4. **Headroom (cache-upper-bound-headspace)**: first establish the upper bound of zero loading with a cache.
5. **Direct collate (direct-collate-into-output)**: `torch.stack(parts, out=out)` into a shared-memory arena.
6. **Queue statistics (queue-stats-bottleneck-locate)**.

## Measurement method
Average over several runs, warm epochs, and ignore differences within run-to-run variation.

## Anti-patterns
"Give the CPU maximally to data loading" is an anti-pattern.

## Sources
- https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/migration/paradigm_shift.rst
- https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_techniques/dedicated_stage_threads.rst
- https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_techniques/jemalloc.rst
- https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_guide/noisy_neighbour.rst
- https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_techniques/direct_allocations.rst
