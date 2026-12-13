# DLR-RM/CAPOF

## Overview
A GP imitation-learning policy + a stabilizing policy that pulls toward demonstration data using the gradient of the GP prediction variance + a MoE policy that mixes in a goal attractor with state-dependent weights (code for a RAS 2026 paper). Pure Python/NumPy.

## Speed claims
None.

## Techniques
1. **Separating decomposition and application**: `capof/gp_scikit.py::fit` runs `cholesky(K+σ²I)` once, `epistemic_gradient` and `epistemic_uncertainty` only `cho_solve`. `check_finite=False`.
2. **Batched analytic gradient computation**: RBF covariance gradients via einsum for n query points at once.
3. **HPO resume**: `bbo/run_bbo.py::_cmaes_optimize` puts previous trials into `CmaEsSampler(source_trials=...)` to warm start; skopt `gp_minimize` BO can also be selected.

## Verification and measurement
- `tests/` unit tests, `examples/robomim/evaluate.sh` success-rate statistics.

## Anti-patterns
- Nothing special (`check_finite=False` can propagate NaN silently).

## Sources
- https://github.com/DLR-RM/CAPOF/blob/ed0df49f32c5d6494a8a5a886d652e7f86844be7/capof/gp_scikit.py
- https://github.com/DLR-RM/CAPOF/blob/ed0df49f32c5d6494a8a5a886d652e7f86844be7/bbo/run_bbo.py
