# dynamicslab/pysensors

- Commit `65400cd1`, Python, MIT, 124 stars. Sparse sensor placement (SSPOR/SSPOC).
- relevance: partial: material for observation reduction and ROM basis selection. Few numerical acceleration techniques.

## Speed claims
None.

## Techniques
- `randomized-svd-subspace-iteration`: `basis/_svd.py` — `TruncatedSVD(algorithm="randomized")`(Halko 2009).
- `pivoted-qr-greedy-selection`: `optimizers/_qr.py`: the `qr(basis.T, pivoting=True)` pivot is the sensor rank. `_ccqr.py`: a Python Householder loop that changes the pivot criterion to `norm - cost`.
- `prior-regularized-reconstruction`: `reconstruction/_sspor.py::_regularized_reconstruction`: `prior_cov = 1/prior**2`, with the noise default being the prior mean.

```python
for j in range(k):
    u, i_piv = qr_reflector(R[j:, j:], self.sensor_costs[p[j:]])
    R[j:, j:] -= np.outer(u, np.dot(u, R[j:, j:]))
```

## Verification
- `tests/` unit tests. No performance measurements.

## Anti-patterns
- CCQR is a pure Python loop, copying all rows at every column exchange.

## Sources
- https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/optimizers/_qr.py
- https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/optimizers/_ccqr.py
- https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/reconstruction/_sspor.py
- https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/basis/_svd.py
