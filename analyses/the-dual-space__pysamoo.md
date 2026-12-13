# the-dual-space/pysamoo

## Overview
A framework that wraps pymoo algorithms in a surrogate (Kriging/RBF, ezmodel) to reduce expensive evaluations. PSAF/GPSAF/SSANSGA2/BO/TuRBO/ParEGO/EHVI/KRVEA and so on. The core value is that `docs/PERFORMANCE.md` lays out the cost structure by measurement. relevance: partial (saving on HPO and expensive simulation evaluations).

## Speed claims
| Item | Value | Source |
|---|---|---|
| Turning BO model_selection off | 2.57 s → 0.31 s per generation, ~6–7x | docs/PERFORMANCE.md |
| Share of ModelSelection.do | ~87% of run time, 121 Kriging fits per generation | Same |
| One ModelSelection.do call | archive 30: 2.8 s / 90: 10.7 s / 170: >115 s | Same |
| GPSAF Kriging vs RBF | 30.3 s vs 2.0 s (IGD 0.038 vs 0.282, NSGA2 0.846) | docs/BENCHMARKING.md |
| One algorithm iteration | PSAF 0.27 s, GPSAF 0.58 s, SSANSGA2 1.16 s | docs/PERFORMANCE.md |

## Techniques
1. **Surrogate-first exploration** (`gpsaf.py::_infill_alpha/_infill_beta`): an alpha tournament + beta generations on the surrogate, then real evaluation. PSAF controls the substitution probability by the surrogate's r2 and a lower bound rho_min.
2. **Archive cap** (`GPSAF._doe`): when n_max_doe is exceeded, cluster to the nearest LHS centers → one per cluster + the current population and the best solution. Caps the O(n³) fit.
3. **Amortizing model selection**: turn it off or run every k generations.
4. **Budget-matched surrogates**: RBF for small budgets.
5. **Cost-breakdown diagnostics**: fit (O(n³)), model selection (multiplicative), acquisition search (minor ~13%).
6. **Performance regression tests** (`tests/test_performance.py`): a loose inequality of "less than half the baseline" + loose golden values.

## Verification and measurement
Golden JSON, reproducibility tests, a `benchmark/core.py` grid of scenario × problem × seed, and demos capped at 180 s.

## Anti-patterns
- The seed is not passed to the clustering LHS → not reproducible only after n_max_doe is exceeded.
- The pinned dependency version breaks on APIs removed from numpy/matplotlib.

## Use in training
When HPO iterations get long, cap the number of GP observations, reselect model and settings periodically, and compare quality + time with 5 seeds.

## Sources
- https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/docs/PERFORMANCE.md
- https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/docs/BENCHMARKING.md
- https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/src/pysamoo/algorithms/gpsaf.py
- https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/src/pysamoo/algorithms/psaf.py
- https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/tests/test_performance.py
