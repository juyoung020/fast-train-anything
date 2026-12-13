# Apply physical unit, length, nesting and relation priors as action probability masks to block invalid candidates (`grammar-prior-action-masking`)

- Category: `problem-structure`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Apply physical unit, length, nesting and relation priors as action-probability masks to block generating invalid candidates

## Cases

### [WassimTenachi/PhySO](../../analyses/WassimTenachi__PhySO.md)

- Evidence: [physo/physym/prior.py · PhysicalUnitsPrior / HardLengthPrior / PriorCollection](https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/physym/prior.py)
- Use in training: Put physics and grammar constraint masks in the RL action space to eliminate evaluation waste (invalid samples).
- Pitfalls: If the prior is too strong it can exclude the correct expression

