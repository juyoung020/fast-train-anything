# Seed on every stochastic entry point; fixed seed gives bitwise reproducibility (`seeded-bit-reproducible-stochastic`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `measurement-error`
- Repositories: 1

Also known as: seed on every stochastic entry point; fixed seed gives bitwise reproducibility

## Cases

### [alphabench/aeroid](../../analyses/alphabench__aeroid.md)

- Evidence: [README.md · Determinism and Honesty](https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/README.md)
- Use in training: Force seeds in Monte Carlo, MCMC, design optimization, and synthetic data so regression comparisons are possible.

