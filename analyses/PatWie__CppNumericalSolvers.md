# PatWie/CppNumericalSolvers (cppoptlib)

## Overview
A header-only C++17 optimization library on Eigen. CRTP function definitions, objective composition via expression templates, L-BFGS (More-Thuente/Hager-Zhang line search), L-BFGS-B, trust-region Newton, augmented Lagrangian. relevance: partial (internal solver for system identification and trajectory optimization).

## Speed claims
| Claim | Source |
|---|---|
| 1st place on 230 of 376 problems (2x the next library), 95% convergence rate, lowest mean nfev | README.md (the benchmark is in a separate repository) |

## Techniques (evidence in comments of `include/cppoptlib/solver/lbfgs.h`)
1. **Relative curvature check** s·y > eps·|s||y|: the earlier cautious criterion rejected 76% of valid pairs on MGH 10 Meyer.
2. **Cache rho at insertion**: removes 2 dot products per pair per iteration, plus removes a bug that discarded pairs by an absolute check.
3. **Preallocated scratch buffers**: in 2~50 dimensions, per-iteration allocation was ~10% of run time.
4. **Preconditioning buffers only inside the second-order branch**: saves ~5% on first-order problems.
5. **Reuse the last line-search evaluation**: zero duplicate evaluations.
6. **Preconditioning only in the center of the two-loop recursion** (Morales-Nocedal), gamma scaling otherwise.
7. **First step 1/|d|, then alpha=1**.
8. **NaN guard**: returns the last finite state.
9. **Dual termination** (gradient norm + plateau) with default/conservative presets (`progress.h`).
10. **CRTP + compile-time dimension**, 11. **finite-difference gradient check utility**.

## Anti-patterns
The earlier implementation's aggressive cautious update and absolute eps check.

## Use in training
When implementing L-BFGS for small parameter fitting (system identification, calibration), apply allocation removal, the relative curvature criterion and the evaluation cache as they are.

## Sources
- https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h
- https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/README.md
- https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/progress.h
