# Auto-select POD rank via Gavish–Donoho optimal hard threshold and energy ratio (`optimal-hard-threshold-rank`)

- Category: `convergence-control`
- Bottleneck: `algorithmic-complexity`
- Repositories: 2

Also known as: Automatic POD rank selection by Gavish-Donoho optimal hard threshold and energy ratio / Automatic SVD rank selection with SVHT (Gavish-Donoho)

## Cases

### [PyDMD/PyDMD](../../analyses/PyDMD__PyDMD.md)

- Evidence: [pydmd/utils.py · _svht, _compute_rank](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/utils.py)
- Use in training: When building a linear model (Koopman/DMD) from trajectory data, choose the rank automatically by a noise threshold.

```
omega = 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43
tau = np.median(sigma_svd) * omega
```

### [mathLab/EZyRB](../../analyses/mathLab__EZyRB.md)

- Evidence: [ezyrb/parallel/pod.py · POD._truncation](https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/parallel/pod.py)
- Use in training: Do not hand-pick the observation/state compression dimension - set it by a noise threshold from the singular-value distribution.

```
def omega(x):
    return 0.56 * x**3 - 0.95 * x**2 + 1.82 * x + 1.43
if self.rank == 0:
    beta = np.divide(*sorted(X.shape))
    tau = np.median(s) * omega(beta)
    rank = np.sum(s > tau)
```

