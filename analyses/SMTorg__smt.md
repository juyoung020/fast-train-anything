# SMTorg/smt

## Overview
A surrogate-model toolbox (930 stars). From the training-speedup view: techniques for making GP training itself fast and stable when replacing expensive evaluations (training, simulation) with surrogate models.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None | - | - |

## Techniques
1. **KPLS**: `surrogate_models/kpls.py`: reduces the number of hyperparameters with PLS principal components.
2. **Cholesky GLS likelihood**: `krg_based/likelihood_eval.py::evaluate`: chol→solve_triangular→economic QR, rcond check, nugget guidance on failure.
3. **LHS multi-start**: `krg_based.py::_optimize_hyperparam`, the best record if Cobyla fails.
4. **Sparse GP**: `sgp.py` FITC/VFE.
5. **Multi-fidelity kriging**: `applications/mfk.py`.
6. **Optional JIT backend**: `rmts_backend.py` numba `njit(cache=True, parallel=True)` + `prange`, JAX keeps the compiled function with `lru_cache`.
7. **Input hash cache**: `utils/caching.py::cached_operation`.

## Verification and measurement
- Per-model tests/, backend agreement tests.

## Anti-patterns
- Silent fallback to numpy when a dependency is absent: degrades performance reproducibility.

## Sources
- https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/krg_based/likelihood_eval.py
- https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/kpls.py
- https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/rmts_backend.py
- https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/utils/caching.py
