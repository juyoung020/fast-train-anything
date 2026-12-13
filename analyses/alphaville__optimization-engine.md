# alphaville/optimization-engine (OpEn) (relevance: partial)

## Overview
An embedded solver generator for nonconvex parametric optimization. The flow is CasADi symbolic model → C function → Rust solver crate, with a PyO3 binding or TCP server template attached. The internal solver is PANOC, and general constraints are handled with an ALM/PM outer loop.

## Speed claims
| Item | Value | Source |
|---|---|---|
| MAV NMPC on Intel Atom | 20 Hz, CPU 15 % | README (one case, no comparison benchmark) |

## Techniques
1. **PANOC** (`rust/src/core/panoc/panoc_engine.rs`): applies L-BFGS to the forward-backward fixed-point residual `gamma_fpr` (`lbfgs_direction`) to build the direction and performs a line search. On sets that are easy to project onto (box, ball, simplex, SOC, etc.; `rust/src/constraints`), quasi-Newton convergence is obtained from first-order information alone.
2. **Lipschitz backtracking**: the initial L comes from a local estimate (`lipschitz_estimator.rs`). If the descent condition is violated, L is doubled, γ is halved and the L-BFGS buffer is cleared. If the cost becomes non-finite, it stops with an error.
3. **Cache object reuse** (`PANOCCache`, `AlmCache`): the work vectors are preallocated. When called repeatedly as in MPC there is no allocation and it can warm start from the previous solution.
4. **ALM/PM schedule** (`alm_optimizer.rs`): the penalty grows ×5 (default) but only when constraint violation has not decreased by the ratio θ. The inner tolerance is tightened progressively with ε←max(ε, βε).
5. **Code generation**: parameters are runtime inputs, so there is no recompilation when their values change.

## Verification and measurement
- Rust unit tests (`core/panoc/tests.rs`, `alm/tests.rs`, `constraints/tests.rs`).
- `python/test/benchmark_open.py`: pytest-benchmark with 20 warmups and 1500 rounds. Parameters are random.

## Use in training
- For small optimizations called every step inside the training loop (safety filters, MPC policy improvement), build a code-generated Rust module and reuse the cache.
- Take the multiplier and tolerance schedules of constrained RL from ALM.

## Sources
- https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/core/panoc/panoc_engine.rs
- https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/core/panoc/panoc_cache.rs
- https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/alm/alm_optimizer.rs
- https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/python/test/benchmark_open.py
