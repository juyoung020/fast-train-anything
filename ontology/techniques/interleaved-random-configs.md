# Stochastically interleave random configurations between surrogate-model proposals (`interleaved-random-configs`)

- Category: `gradient-free`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Probabilistically interleave random configs between surrogate proposals

## Cases

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- Evidence: [smac/random_design/probability_design.py · ProbabilityRandomDesign](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/random_design/probability_design.py), [smac/acquisition/maximizer/local_and_random_search.py · LocalAndSortedRandomSearch (Random configurations are interleaved)](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/acquisition/maximizer/local_and_random_search.py)
- Use in training: In HPO loops explore a fixed share (e.g. 20%) with random configs to avoid getting trapped by surrogate bias.
- Pitfalls: Prevents search from stalling when surrogate predictions become near-constant (uninformative model). Setting the probability to 0 loses the convergence guarantee

