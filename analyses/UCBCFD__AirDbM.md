# UCBCFD/AirDbM

## Overview
Companion code for Design-by-Morphing airfoil optimization (JCDE 2026). The shape is built as a weighted sum of 12 baseline airfoils (Python), the maximum lift-to-drag ratio and stall margin are computed with an XFOIL angle-of-attack scan, and MATLAB `ga` (single-objective, twice) → `gamultiobj` (multi-objective) run on a parpool of 128 workers. The only part related to training speed is the "operation of parallel black-box evaluation", so relevance is partial.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| Design variables halved (25→12), hypervolume improved | README.md | No wall-clock measurement, a convergence-quality claim |

## Techniques
- **compact-basis-design-space (new)**: weighted sum of 12 baseline shapes chosen by forward search → dimensionality reduction. `pyRunDbM/main.py` dbm_baseline_names_python.
- **parallel-population-evaluation**: `AirOptimizer.m` parpool(128) + UseParallel. A population of 376 is not a multiple of 128 (estimated: workers idle in the last batch).
- **thread-oversubscription-guard (new)**: `maxNumCompThreads(1)`: prevents oversubscription from 128 workers × internal threads.
- **multi-instance-isolated-sims**: `airfoil_wrapper.m` UUID temporary folders prevent XFOIL file collisions.
- **coarse-probe-then-dense**: `airfoilEval/xfoil_scan.m` 1° scan → 0.25° only for ±4 cells around the maximum.
- **resolution-escalation-retry (new)**: `airfoilEval/airfoil_func_calls.m` retry with panels 100/150/200.
- **failed-eval-penalty-value**: failures and CL/CD>300 get objective value 0.
- **persistent-disk-result-cache**: `pyRunDbM/airfoil_io.py` airfoil_pydb.pkl.
- **step-checkpoint-restart**: restart from GAOutput_SO/MO.mat, `gaoutfun.m` record per generation.

## Verification
No tests. Only optimization result .mat files and a reconstruction MAE table.

## Anti-patterns
- Per-evaluation folder copy + Python process + loading 1,600 DB entries + XFOIL text I/O: large pre- and post-processing cost (estimated). It would shrink if resident workers kept the baseline shapes in memory.
- `airfoil_func_calls.m` loop: a structure in which panel_level rises even on success and error_flag can be overwritten with 77 at 3 (interpretation from reading code, not confirmed by running).

## Sources
- https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/AirOptimizer.m
- https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/airfoil_wrapper.m
- https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/airfoilEval/airfoil_func_calls.m
- https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/airfoilEval/xfoil_scan.m
- https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/airfoilEval/xfoil_alpha.m
- https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/pyRunDbM/main.py
- https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/pyRunDbM/airfoil_io.py
- https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/gaoutfun.m
