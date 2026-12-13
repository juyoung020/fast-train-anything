# dynamicslab/pysindy

## Overview
The standard Python implementation of SINDy, which finds sparse nonlinear dynamical equations from data. A mathematical tool for "replacing an expensive simulation with a small symbolic model" rather than performance engineering. relevance: partial.

## Speed claims
None.

## Techniques
1. **STLSQ** (sequential-thresholded-least-squares, new): `optimizers/stlsq.py`: ridge → threshold → re-regression, stops when the support set is unchanged (`_no_change`).
2. **Unbiased refit** (unbias-refit, new): `optimizers/base.py` `_unbias`.
3. **Weak form** (weak-form-integration-by-parts, new): `_weak.py`: integration by parts moves the derivative onto the test function.
4. **Bagging ensemble** (bagging-ensemble-sparse-regression, new): `EnsembleOptimizer`.
5. **MIOSR warm start** (miqp-warm-start, new): Gurobi MIQP `warm_start`.

## Anti-patterns
- On LinAlgWarning, alpha is automatically doubled: a silent model change.

## Sources
- https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/optimizers/stlsq.py
- https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/optimizers/base.py
- https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/_weak.py
- https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/optimizers/miosr.py
