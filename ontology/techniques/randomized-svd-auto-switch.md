# Auto-select randomized SVD by complexity estimate (`randomized-svd-auto-switch`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Automatically choose randomized SVD by a complexity estimate

## Cases

### [mathLab/ATHENA](../../analyses/mathLab__ATHENA.md)

- Evidence: [athena/subspaces.py · Subspaces._check_rsvd](https://github.com/mathLab/ATHENA/blob/bfd14a1bdad66bfac8b34164ee5603bdbf74bdad/athena/subspaces.py)
- Use in training: Switch large snapshot and gradient matrices to randomized SVD only when they exceed a size threshold.
- Pitfalls: rsvd is not implemented for vector-valued outputs (3D gradient tensors)

```
svd_complexity = n_samples * n_pars * dim
rsvd_complexity = n_samples * n_pars * np.log(dim) + (n_samples + n_pars) * dim**2
return svd_complexity > rsvd_complexity and (n_samples > 10000 or n_pars > 10000)
```

