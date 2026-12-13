# Bootstrap confidence intervals for eigenvalues and subspace distances (`bootstrap-uncertainty-ranges`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Eigenvalue and subspace-distance confidence intervals by bootstrap

## Cases

### [mathLab/ATHENA](../../analyses/mathLab__ATHENA.md)

- Evidence: [athena/subspaces.py · Subspaces._compute_bootstrap_ranges](https://github.com/mathLab/ATHENA/blob/bfd14a1bdad66bfac8b34164ee5603bdbf74bdad/athena/subspaces.py)
- Use in training: Judge whether the sample count is enough by the wobble of the dimension-reduction result.
- Pitfalls: n_boot (default 100) times the cost

