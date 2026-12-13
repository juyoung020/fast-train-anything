# Pass the remaining time budget to inner solvers (`time-budget-propagation`)

- Category: `convergence-control`
- Bottleneck: `tail-latency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Pass the remaining time budget to the inner solver

## Cases

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- Evidence: [src/MultiObjectiveAlgorithms.jl · _check_premature_termination](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/MultiObjectiveAlgorithms.jl)
- Use in training: In HPO/eval loops, pass only the remaining budget to subtasks so the last task does not exceed the overall budget.
- Pitfalls: Only partial results are returned, so always check the status code

```
time_remaining = time_limit - (time() - model.start_time)
if time_remaining <= 0 ... return MOI.TIME_LIMIT
MOI.set(model.inner, MOI.TimeLimitSec(), time_remaining)
```

