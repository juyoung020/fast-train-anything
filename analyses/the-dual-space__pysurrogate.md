# the-dual-space/pysurrogate

## Overview
Unifies surrogates such as Kriging (DACE), KPLS, RBF, SVR, KNN, forests and DeepKernelGP under a fit/predict/refit contract. Its own Problem/Optimizer (LBFGS, PatternSearch, Boxmin, Adam, Restart) plus model selection and landscape analysis. relevance: partial.

## Speed claims
None.

## Techniques
1. **Batch evaluation of hyperparameter candidates** (`src/pysurrogate/dace/fit.py::batch_obj_grad`): a (J,n,n) correlation tensor → batched Cholesky/GLS. One set of LAPACK instead of J Python fits. Training: batched evaluation of HPO candidates.
2. **Batch first, piecewise on failure** (`_cholesky_batch`): only non-positive-definite pieces get an infeasible mask.
3. **Infeasible = infinite objective** (`DaceFitError`): a bad score instead of stopping the search. No automatic repair of a hidden nugget.
4. **Screen then polish** (`optimizer/restart.py::Restart`): rank 64 LHS points with only the cheap objective → L-BFGS on only the top 8. Screening skips Rinv, derivatives and trace with `with_grad=False`.
5. **Invariant hoisting**: the theta-independent component difference D is computed only once.
6. **(10+n)·eps jitter + rcond check**.
7. **Local RNG**: a local generator per split.

## Anti-patterns
- Mixing validation early stopping with multistart search makes patience trigger at the wrong time → HeldOut uses only single warm-start descent (`dace/selection.py` comment).

## Sources
- https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/fit.py
- https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/optimizer/restart.py
- https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/selection.py
- https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/core/partitioning.py
