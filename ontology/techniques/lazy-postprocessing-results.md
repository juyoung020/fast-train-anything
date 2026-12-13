# Store only state during sim; compute and cache output/event results on access (LazySimResult) (`lazy-postprocessing-results`)

- Category: `postprocessing-reduction`
- Bottleneck: `postprocessing-cost`, `python-overhead`
- Repositories: 1

Also known as: Do not compute outputs and event states during simulation but store only states, computing and caching on access (LazySimResult)

## Cases

### [nasa/progpy](../../analyses/nasa__progpy.md)

- Evidence: [src/progpy/sim_result.py · LazySimResult (fcn: x -> z, is_cached, clear)](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/sim_result.py), [src/progpy/predictors/monte_carlo.py · outputs = LazySimResult(fcn=self.model.output, _copy=False)](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/predictors/monte_carlo.py)
- Use in training: For logging and metric observation transforms during rollouts, accumulate only raw states in the buffer and compute at log time (or not at all).
- Pitfalls: Because it is computed on later access, the cache must be cleared with clear when the state changes.

```
inputs = SimResult(_copy=False)
states = SimResult(_copy=False)
outputs = LazySimResult(fcn=self.model.output, _copy=False)
event_states = LazySimResult(fcn=es_eqn, _copy=False)
```

