# In parameter sweeps warm-start the next solve from the previous solution (continuation) (`param-sweep-warm-start`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Warm-start the next solve from the previous solution in a parameter sweep (continuation)

## Cases

### [peterdsharpe/AeroSandbox](../../analyses/peterdsharpe__AeroSandbox.md)

- Evidence: [aerosandbox/optimization/opti.py · Opti.solve_sweep (update_initial_guesses_between_solves → set_initial_from_sol)](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/optimization/opti.py)
- Use in training: When building trim and optimal-trajectory datasets over a flight-condition grid, starting from a neighboring solution cuts iterations.
- Pitfalls: The sweep is serial (Running optimization sweep in serial)

