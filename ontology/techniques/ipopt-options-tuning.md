# IPOPT adaptive mu + fast_step_computation, optional CasADi jit and expand (`ipopt-options-tuning`)

- Category: `algo-selection`
- Bottleneck: `iteration-count`, `python-overhead`
- Repositories: 1

## Cases

### [peterdsharpe/AeroSandbox](../../analyses/peterdsharpe__AeroSandbox.md)

- Evidence: [aerosandbox/optimization/opti.py · Opti.solve (ipopt.mu_strategy=adaptive, ipopt.fast_step_computation=yes, jit, expand, detect_simple_bounds)](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/optimization/opti.py)
- Use in training: For large sparse NLPs (trajectory optimization), cut solve time with adaptive mu and expand (unrolling to SX) instead of default options.
- Pitfalls: jit, expand and detect_simple_bounds have a "TODO document" in the code - insufficiently verified

