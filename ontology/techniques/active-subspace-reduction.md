# Find the active subspace by eigendecomposition of gradient covariance to reduce input dimension (`active-subspace-reduction`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`, `sample-efficiency`
- Repositories: 1

Also known as: Find the active subspace by eigendecomposition of the gradient covariance to reduce input dimension

## Cases

### [mathLab/ATHENA](../../analyses/mathLab__ATHENA.md)

- Evidence: [athena/subspaces.py · Subspaces._build_decompose_cov_matrix](https://github.com/mathLab/ATHENA/blob/bfd14a1bdad66bfac8b34164ee5603bdbf74bdad/athena/subspaces.py), [athena/active.py · ActiveSubspaces.fit](https://github.com/mathLab/ATHENA/blob/bfd14a1bdad66bfac8b34164ee5603bdbf74bdad/athena/active.py)
- Use in training: When reward/design function inputs have tens of dimensions, find only the few important directions from gradient samples and run HPO and surrogates in that subspace.
- Pitfalls: Without gradients it uses 'local' local linear-regression gradients, which lowers accuracy

