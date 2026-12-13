# Collocation with Hammersley, Sobol, Halton, LHS low-discrepancy samples (`low-discrepancy-collocation`)

- Category: `data-pipeline`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Collocation with low-discrepancy samples (Hammersley, Sobol, Halton, LHS)

## Cases

### [lululxvi/deepxde](../../analyses/lululxvi__deepxde.md)

- Evidence: [deepxde/geometry/sampler.py · sample](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/geometry/sampler.py)
- Use in training: Draw reset initial conditions and domain randomization from low-discrepancy sequences instead of pseudorandom ones to cover the space evenly with fewer samples.

