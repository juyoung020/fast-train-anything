# camUrban/PteraSoftware

## Overview
A VLM/UVLM Python package for flapping flight. The core is the Numba `@njit(cache=True, parallel=True)` Biot-Savart kernel and **thread-count management per kernel call**. relevance: partial (valuable as an example of managing CPU thread synchronization cost).

## Speed claims
| Source | Content |
|---|---|
| README | Most steady runs under 1 second, unsteady under 1 minute |
| solver_run_time.csv (Ryzen 9 9950X) | 5.2.0 vs 5.1.0: 4E12-evaluation UVLM 1,614 s (1.11x), small steady 2E05 evaluations 0.0054 s (0.80x, regression) |

## Techniques
1. **GRAIN=10,000 evaluations/thread**: `threads_for_launch`: small calls are single-threaded, with a cap on the number of points. `numba.set_num_threads` is set and restored around the call.
2. **Pool width capped at 3/4**: using all cores lets one background task delay the closing barrier (comment: fastest under all non-idle conditions).
3. **workqueue layer warning**: without TBB/OpenMP every call carries a large fixed cost.
4. **Per-point counters then serial summation**: removes contention inside prange.
5. **Invariant serial pre-pass**: per-vortex c1 and c2 moved outside the parallel loop; free-flight sub-iterations compute wake induced velocities once per step and reuse them.
6. **Preallocate wake arrays per step**, 7. **content-hash JSON solution cache** (schema version 10).
8. **Benchmark provenance recorded**: stack reconstructed at release date, same host only, no headline averages.

## Verification
CI unit tests + NUMBA_JIT_COVERAGE, reproduction of the Katz-Plotkin textbook, comparison with Yeo 2011 experiments.

## Anti-patterns
The small-configuration regression (0.80x) would be buried by looking only at the mean; it is revealed by per-configuration charts. Estimated: dense `np.linalg.solve` every step.

## Sources
- https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_aerodynamics_functions.py
- https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_unsteady_ring_vortex_lattice_method.py
- https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_convergence_cache.py
- https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/docs/website/performance.md
- https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/docs/_static/benchmarks/solver_run_time.csv
