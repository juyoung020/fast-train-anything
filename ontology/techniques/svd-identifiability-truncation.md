# Use Jacobian SVD to find condition number and weakly identifiable directions, truncate covariance and warn (`svd-identifiability-truncation`)

- Category: `problem-structure`
- Bottleneck: `correctness-risk`, `ill-conditioning`
- Repositories: 1

Also known as: Use Jacobian SVD to find condition number and weakly identifiable directions, truncate covariance, and warn

## Cases

### [alphabench/aeroid](../../analyses/alphabench__aeroid.md)

- Evidence: [src/aeroid/estimation.py · _identifiability](https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/estimation.py)
- Use in training: When setting domain-randomization ranges from data, first find parameter combinations the data cannot distinguish and fix or tie them.

```
_, singular_values, vt = np.linalg.svd(jacobian, full_matrices=False)
condition = float(singular_values[0] / smallest) if smallest > 0 else np.inf
```

