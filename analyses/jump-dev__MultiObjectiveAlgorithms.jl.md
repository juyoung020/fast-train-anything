# jump-dev/MultiObjectiveAlgorithms.jl (MOA)

## Overview
A JuMP/MathOptInterface wrapper Optimizer. It turns a multi-objective problem into a sequence of single-objective subproblems and calls an inner solver (HiGHS, Gurobi, etc.) repeatedly. Algorithms: Lexicographic (default), Dichotomy, Chalmet, ε-Constraint, Tamby-Vanderpooten (TV), Kirlik-Sayin, Dominguez-Rios, Sandwiching, etc. relevance: partial (an exact method for multi-objective HPO and reward-weight search).

## Speed claims (papers/Dowson_et_al_2026/final_results.out, columns = points / subproblems / seconds / inner solver %)
| Objectives | n | Algorithm | Solver | Points | Subproblems | Seconds | Inner % |
|---|---|---|---|---|---|---|---|
| 2 | 200 | Dichotomy | Gurobi | 34.7 | 68.9 | 1 | 88 |
| 2 | 200 | EpsilonConstraint | HiGHS | 405.4 | 813.8 | 351 | 100 |
| 2 | 200 | TV | Gurobi | 405.4 | 818.2 | 31 | 99 |
| 2 | 200 | TV | HiGHS | 405.4 | 818.6 | 366 | 100 |
| 4 | 50 | TV | Gurobi | 2240.1 | 20570.2 | 1042 | 68 |

Key point: for 2 objectives, 99% of the time is in the inner solver. The choice of solver determines a 12x difference more than the outer algorithm. As objectives increase, the share of search-region management (outer) grows to 32%.

## Techniques
1. **Add constraints once + modify only the right-hand side** (`src/algorithms/TambyVanderpooten.jl::_minimize_multiobjective!`): all ε constraints are added at the start and the loop does only `MOI.set(inner, ConstraintSet(), ci, LessThan(u_i-1))`. Avoids model reconstruction cost and loss of the solver's internal state. Training: make MPC/HPO inner problems parameter-update style.
2. **Warm start from neighboring solutions**: pass the parent search region's solution with `VariablePrimalStart` (after checking support).
3. **Turning off optional extra computation**: `ComputeIdealPoint=false` saves as many solves as the number of objective dimensions.
4. **Separating inner and total time**: `optimize_inner!` accumulates `solve_time_inner` and `subproblem_count` → the "Inner %" column of the paper's table. Bottleneck location in numbers.
5. **Time-budget propagation**: `_check_premature_termination` sets the remaining time on the inner solver's `TimeLimitSec`.
6. **atol-dominated judgment and rounded sorting**: `filter_nondominated`, `_sort!`. A sorting problem (#181) that failed only on Linux because of a HiGHS minor-version difference was solved with a rounding key.
7. **Integer-objective structure**: the strict inequality y<u with `u-1`, and the nadir upper bound with `yN+1`.
8. **Function barrier**: separation of `minimize_multiobjective!` → `_minimize_multiobjective!` for type stability.
9. **Algorithm applicability table**: the README's table by problem type. Dichotomy gives only supported solutions (68.9 subproblems), TV/ε the full front (~818).

## Verification and measurement
- `test/vOptLib.jl`: compared against a known nondominated-set JSON (reference parity).
- `papers/.../main.jl`: 10 instances repeated, per-line log append (interruption tolerant), then averaged.

## Anti-patterns
- Leaving floating-point objective-value sorting as is makes the order differ per platform.

## Sources
- https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/algorithms/TambyVanderpooten.jl
- https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/MultiObjectiveAlgorithms.jl
- https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/papers/Dowson_et_al_2026/final_results.out
