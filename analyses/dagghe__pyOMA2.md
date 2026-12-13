# dagghe/pyOMA2

## Overview
Python for operational modal analysis (FDD, SSI-cov/dat, pLSCF). Not a performance-oriented repository, but one linear-algebra reuse technique for order sweeps is valuable.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None | - | SSI_fast has only the description "computationally more efficient" |

## Techniques
1. **One QR, reuse leading blocks per order**: `functions/ssi.py::SSI_fast`. The default `SSI` does `pinv(Obs[...])` for each order, while the fast version does `Q,R=qr(Oup)`, `S=QᵀOdw`, then `A_n = R[:n,:n]^{-1} S[:n,:n]`.
2. **QR compression that computes only R**: `build_hank` 'dat' method `np.linalg.qr(Ys.T, mode="r")`.

## Verification and measurement
- pytest. No performance measurement.

## Anti-patterns
- pinv every time in the order sweep (`SSI`): it misses a structure where the decomposition could be reused.

## Sources
- https://github.com/dagghe/pyOMA2/blob/8aad6c402dd2220daaff5d498498a2f5beded314/src/pyoma2/functions/ssi.py
