# sandialabs/pyapprox

## Overview
Sandia's high-dimensional approximation and UQ library (monorepo, 1,800 files). The core is not computational kernels but the mathematics of "reducing the number of expensive model evaluations".

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None | - | - |

## Techniques
1. **ACV/MLMC/MFMC sample allocation**: `statest/acv/allocation.py`: allocation that minimizes variance under a budget from model costs and covariances, gradient optimization with torch replication, and the budget kept by rounding down.
2. **Incremental Cholesky**: `util/linalg/incremental_cholesky.py` L·L⁻¹ rank-1 update, a pivoted-Cholesky numba version.
3. **Cost-aware adaptive sparse grid**: `surrogates/sparsegrids/adaptive_fitter.py` surplus/cost priority.
4. **Swappable parallel backends**: `interface/parallel/` joblib, futures, mpire.
5. **NumPy/Torch dual backend**: `util/backends/`.

Use in training: if policy evaluation uses a low-fidelity simulation as a control variate for variance reduction (1), the number of high-fidelity rollouts drops.

## Verification and measurement
- CI tests/lint, a benchmarks package.

## Anti-patterns
- Not applicable.

## Sources
- https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/statest/acv/allocation.py
- https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/util/linalg/incremental_cholesky.py
- https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/surrogates/sparsegrids/adaptive_fitter.py
