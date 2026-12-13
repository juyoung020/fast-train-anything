# pnkraemer/probdiffeq

## Overview
A JAX probabilistic ODE solver (Gaussian filters and smoothers). The goal is uncertainty estimation rather than speed itself, but the high-dimensional structure decomposition and the measurement method are worth consulting.

## Speed claims
None.

## Techniques
1. **State-space decomposition** (`ssm_impl_isotropic.py`, `ssm_impl_blockdiag.py`, `ssm_impl_matfree.py`): isotropic (shared covariance), blockdiag (per-dimension blocks `vmap`), matfree.
2. **Square-root QR covariance** (`util/cholesky_util.py::revert_conditional`): numerically stable. Beware of mixing right and left square roots.
3. **scan save points + while_loop rejection loop** (`solvers_via_adaptive_steps.py`): while_loop can be injected (an equinox reverse-differentiation version).
4. **PI controller** (`controllers.py`): safety 0.95, factor [0.2,10], exponents 0.3/0.4.
5. **work-precision measurement** (`util/benchmark_util.py`): separate the first run (compilation), `block_until_ready`, `assert_finite` (jax_debug_nans cannot see repeated jit calls), time upper bound.

## Verification and measurement
`benchmarks/A0~A5,B0` (LSODA reference RMSE), `D0` convergence order, CI pytest.

## Anti-patterns
Nothing in particular.

## Sources
- https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/util/benchmark_util.py
- https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/util/cholesky_util.py
- https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/_ivpsolve/solvers_via_adaptive_steps.py
- https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/_probdiffeq/ssm_impl_blockdiag.py
- https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/benchmarks/A4_work-precision-linear-high-dimensional.py
