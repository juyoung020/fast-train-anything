# Move derivatives onto test functions via test-function integrals and integration by parts to avoid differentiating noisy data (`weak-form-integration-by-parts`)

- Category: `problem-structure`
- Bottleneck: `numerical-drift`, `sample-efficiency`
- Repositories: 1

Also known as: Test-function integration + integration by parts moves derivatives onto test functions, avoiding differentiation of noisy data

## Cases

### [dynamicslab/pysindy](../../analyses/dynamicslab__pysindy.md)

- Evidence: [pysindy/_weak.py · _derivative_weights / SemiTerm](https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/_weak.py)
- Use in training: When identifying dynamics from noisy measured trajectories, use weak-form regression instead of numerical differentiation for robustness.
- Pitfalls: Subdomain selection affects results (_make_domains)

```
Libraries are flattened via distributive property, then integrated by parts
to move derivatives onto test function.
```

