# mathLab/EZyRB

## Overview
A non-intrusive reduced-order-model library: Database (parameters, snapshots) → Reduction (POD/AE) → Approximation (RBF/GPR/ANN/linear/KNN) → ReducedOrderModel. Replaces expensive simulations with surrogates.

## Speed claims
None.

## Techniques
1. **POD + interpolation ROM**: `reducedordermodel.py::fit/predict`, plugins (scaler, shift, aggregation).
2. **Optimal hard-threshold rank**: `POD._truncation`: if rank=0, Gavish–Donoho ω(β)·median(s); if 0<rank<1, cumulative energy.
3. **Randomized SVD/correlation matrix**: `_rsvd` (Halko, subspace_iteration), `_corrm` (snapshot method, `save_memory` loop).
4. **PyCOMPSs task parallelism**: `@task` and `compss_wait_on` of `ezyrb/parallel/*`.

## Verification and measurement
- `test_error`, `kfold_cv_error`, `loo_error`.

## Anti-patterns
- `save_memory` correlation matrix in a double Python loop.

## Sources
- https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/reduction/pod.py
- https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/parallel/pod.py
- https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/reducedordermodel.py
