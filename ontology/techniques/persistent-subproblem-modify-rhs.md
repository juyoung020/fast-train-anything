# Add subproblem constraints once and reuse by changing only the right-hand side (`persistent-subproblem-modify-rhs`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Add subproblem constraints once and reuse them by changing only the RHS

## Cases

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- Evidence: [src/algorithms/TambyVanderpooten.jl · _minimize_multiobjective!](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/algorithms/TambyVanderpooten.jl)
- Use in training: When repeatedly solving similar optimizations (e.g. MPC/HPO inner problems), do not rebuild the model; change only parameters (RHS) to keep solver internal state.
- Pitfalls: Must restore with MOI.delete.(model, ε_constraints) at the end to reuse the model

```
# Instead of adding and deleting constraints during the algorithm, we add
# them all here at the beginning.
ε_constraints = [MOI.Utilities.normalize_and_add_constraint(inner, f_i, MOI.LessThan(yN[i] + obj_constants[i])) ...]
...
MOI.set(inner, MOI.ConstraintSet(), ε_constraints[i], set)
```

