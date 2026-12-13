# Greedy sensor (row) ranking with a single column-pivoted QR (`pivoted-qr-greedy-selection`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

## Cases

### [dynamicslab/pysensors](../../analyses/dynamicslab__pysensors.md)

- Evidence: [pysensors/optimizers/_qr.py · QR.fit (scipy qr(basis.T, pivoting=True) → pivots_)](https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/optimizers/_qr.py), [pysensors/optimizers/_ccqr.py · CCQR.fit / qr_reflector (argmax norm(r[:,i]) - costs[i])](https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/optimizers/_ccqr.py)
- Use in training: Pick observation reduction (which states/sensors feed the policy) with one QR pivot pass instead of combinatorial search.
- Pitfalls: CCQR is a pure Python loop Householder — much slower than LAPACK pivoted QR (estimate)
- Pitfalls: If n_features > n_samples, ranking is guaranteed only for the first n_samples

```
for j in range(k):
    u, i_piv = qr_reflector(R[j:, j:], self.sensor_costs[p[j:]])
    i_piv += j
    p[[j, i_piv]] = p[[i_piv, j]]
    R[:, [j, i_piv]] = R[:, [i_piv, j]]
    R[j:, j:] -= np.outer(u, np.dot(u, R[j:, j:]))
```

