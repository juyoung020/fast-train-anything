# Grow step size to fit the remaining time budget (`wallclock-budget-schedule`)

- Category: `convergence-control`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Grow the step size to fit the remaining time budget

## Cases

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- Evidence: [smcpy/smc/samplers.py · FixedTimeSampler.optimize_step](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/samplers.py), [smcpy/smc/samplers.py · MaxStepSampler](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/samplers.py)
- Use in training: In sweeps and calibrations that must finish within a fixed training time, compress the schedule using the remaining time
- Pitfalls: Extrapolates the next step's time from the previous step's time - exceeds the budget if per-step cost changes a lot

```
estimated_two_step_future_time = 2 * (self.prev_time_step) + self._time_history[-1]
if estimated_two_step_future_time >= self.final_time:
    return 1
```

