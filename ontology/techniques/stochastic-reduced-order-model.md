# Approximate distributions with a few weighted samples (SROM), minimizing moment, CDF and correlation error (`stochastic-reduced-order-model`)

- Category: `model-reduction`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Approximate a probability distribution with a few weighted samples (SROM), minimizing moment, CDF and correlation errors

## Cases

### [nasa/SROMPy](../../analyses/nasa__SROMPy.md)

- Evidence: [SROMPy/srom/SROM.py · SROM](https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/srom/SROM.py), [SROMPy/optimize/ObjectiveFunction.py · ObjectiveFunction](https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/optimize/ObjectiveFunction.py), [SROMPy/srom/SROMSurrogate.py · SROMSurrogate](https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/srom/SROMSurrogate.py)
- Use in training: Represent a domain-randomization parameter distribution with tens of weighted samples instead of thousands to cut evaluation and training cost.
- Pitfalls: A small SROM size misses the tail distribution

