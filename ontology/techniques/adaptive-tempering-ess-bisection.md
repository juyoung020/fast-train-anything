# Choose the next tempering exponent by bisection toward a target ESS (`adaptive-tempering-ess-bisection`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`, `sample-efficiency`
- Repositories: 1

Also known as: Choose the next tempering exponent by bisection to an ESS target

## Cases

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- Evidence: [smcpy/smc/samplers.py · AdaptiveSampler.optimize_step / predict_ess_margin](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/samplers.py)
- Use in training: Decide curriculum and difficulty schedules automatically instead of fixing them so that the effective sample count of the next stage is at least the target ratio
- Pitfalls: Without a lower bound via min_dphi, the number of steps explodes when the posterior is peaked

```
if not self._full_step_meets_target(phi_old, particles, target_ess):
    phi = bisect(self.predict_ess_margin, phi_old, 1,
                 args=(phi_old, particles, target_ess))
```

