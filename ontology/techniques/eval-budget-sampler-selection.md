# Switch sampler type by time budget and evaluation-count budget (`eval-budget-sampler-selection`)

- Category: `convergence-control`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Switch the sampler type according to a time budget or evaluation-count budget

## Cases

### [nasa/pysips](../../analyses/nasa__pysips.md)

- Evidence: [pysips/sampler.py · _smc_call](https://github.com/nasa/pysips/blob/6fb2fc66ba03c791b3aae12076f4a7efcd087a46/pysips/sampler.py)
- Use in training: Explicitly provide two modes that cut hyperparameter and policy search by a wall-clock budget or an environment-step budget.
- Pitfalls: max_time takes priority over max_equation_evals - if both are given the evaluation budget is ignored

```
if max_time is not None:
    smc = FixedTimeSampler(kernel, max_time, ...)
elif max_equation_evals is not None:
    max_steps = max_equation_evals // (num_particles * num_mcmc_samples)
    smc = MaxStepSampler(kernel, max_steps=max_steps, ...)
else:
    smc = AdaptiveSampler(kernel, ...)
```

