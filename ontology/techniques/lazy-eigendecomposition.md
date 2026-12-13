# O(n^3) eigendecomposition only once every few generations (`lazy-eigendecomposition`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Do the O(n^3) eigendecomposition only once every few generations

## Cases

### [CMA-ES/pycma](../../analyses/CMA-ES__pycma.md)

- Evidence: [cma/sampler.py · GaussFullSampler.update_now](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/sampler.py), [cma/evolution_strategy.py · CMAEvolutionStrategy.__init__ (lazy_update_gap = 1/(c1+cmu)/N/10)](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/evolution_strategy.py)
- Use in training: When searching policy parameters directly with CMA-ES/ES and n is in the hundreds or more, stretch the decomposition period with the learning rate to bring per-generation cost down to O(n^2).
- Pitfalls: Interval set automatically inversely proportional to learning rate c1+cmu (override with updatecovwait). Too large and the sampling distribution drifts from the actual C

```
if (self.count_tell < self.last_update + lazy_update_gap or
    lazy_update_gap == self.count_tell - self.last_update == 0):
    return
self._updateC()
self._decompose_C()
```

