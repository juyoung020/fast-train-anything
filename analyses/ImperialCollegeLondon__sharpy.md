# ImperialCollegeLondon/sharpy

## Overview
Nonlinear aeroelastic simulation of high-aspect-ratio aircraft (Python framework + C++ UVLM, Fortran xbeam submodule). Its value from a training view is the set of tools for "large linearized model → ROM with a few dozen states".

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None | - | - |

## Techniques
1. **Native hot loop + ctypes**: `aero/utils/uvlmlib.py` libuvlm, `NumCores` options.
2. **Low-rank squared Smith balanced truncation**: `rom/utils/librom.py::low_rank_smith`: accumulate A^(2^k) with `AT=AT@AT`, SVD truncation each iteration (tolSVD). `balfreq` uses Gauss-Legendre/trapezoid weights for the frequency-limited Gramian.
3. **Krylov moment matching**: `rom/krylov.py`: one_sided/dual_rational/mimo_rational Arnoldi, and if unstable, r-1 with `restart_arnoldi`.
4. **LU reuse**: `linear/src/linuvlm.py` `lu_factor(A0)` then several `lu_solve`.
5. **Mixed dense/sparse**: `linear/src/libsparse.py`, `use_sparse=True` default.
6. **JAX constraint Jacobian**: `structure/utils/lagrangeconstraintsjax.py` jacfwd/jacrev selectable.

Use in training: for an RL environment of an aeroelastic airframe, using a linearized + balanced-truncation ROM as the environment dynamics makes the cost per step a matrix multiplication with a few dozen states (estimated).

## Verification and measurement
- `tests/linear/rom/` ROM accuracy tests, `balfreq_profiling`.

## Anti-patterns
- Old-version functions coexist (`balreal_iter_old`), making it confusing which path is the default.

## Sources
- https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/rom/utils/librom.py
- https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/rom/krylov.py
- https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/linear/src/linuvlm.py
- https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/aero/utils/uvlmlib.py
- https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/structure/utils/lagrangeconstraintsjax.py
