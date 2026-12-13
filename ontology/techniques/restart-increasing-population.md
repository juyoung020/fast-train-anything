# IPOP/BIPOP restarts (population doubling) (`restart-increasing-population`)

- Category: `gradient-free`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: IPOP/BIPOP restarts (doubling population)

## Cases

### [CMA-ES/pycma](../../analyses/CMA-ES__pycma.md)

- Evidence: [cma/evolution_strategy.py · fmin2(restarts=, incpopsize=2, bipop=False)](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/evolution_strategy.py)
- Effect: claim: On Rastrigin, global optimum usually after 5 restarts; source: cma/evolution_strategy.py; conditions: docstring statement, not a measurement
- Use in training: For policy/config search over multimodal reward landscapes, try fast convergence with a small population and restart with a larger one on failure.

```
for irun in range(1 + restarts['maxrestarts']):
    options['popsize'] = int(es.sp.popsize * incpopsize + 1/2)
```

