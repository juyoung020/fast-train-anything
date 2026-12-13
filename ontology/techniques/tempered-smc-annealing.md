# Introduce likelihood gradually with adaptive-tempering (phi 0 to 1) SMC (`tempered-smc-annealing`)

- Category: `gradient-free`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Introduce the likelihood gradually with adaptive-tempering (phi 0 to 1) SMC

## Cases

### [nasa/pysips](../../analyses/nasa__pysips.md)

- Evidence: [pysips/sampler.py · run_smc / AdaptiveSampler](https://github.com/nasa/pysips/blob/6fb2fc66ba03c791b3aae12076f4a7efcd087a46/pysips/sampler.py), [pysips/metropolis.py · Metropolis.smc_metropolis](https://github.com/nasa/pysips/blob/6fb2fc66ba03c791b3aae12076f4a7efcd087a46/pysips/metropolis.py)
- Use in training: A way to move the population without early collapse by raising the likelihood weight slowly in multimodal search spaces (expression structure, policy structure).
- Pitfalls: Covariance computation is turned off because of object parameters (hack smc._mutator._compute_cov = False) - depends on library internal attributes

