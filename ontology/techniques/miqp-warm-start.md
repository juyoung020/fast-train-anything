# Warm-start mixed-integer best subset selection (MIOSR) with previous coefficients (`miqp-warm-start`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Warm-start mixed-integer optimal subset selection (MIOSR) from previous coefficients

## Cases

### [dynamicslab/pysindy](../../analyses/dynamicslab__pysindy.md)

- Evidence: [pysindy/optimizers/miosr.py · MIOSR._make_model(warm_start)](https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/optimizers/miosr.py)
- Use in training: When re-solving over varying sparsity k, reuse previous solution to prune branch-and-bound.
- Pitfalls: Requires commercial gurobipy solver; time limit can stop optimality proof

