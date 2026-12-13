# Trim Newton solver combining residual scaling, condition-number (rcond) checks, and bound-clamping backtracking line search (`scaled-bounded-newton-linesearch`)

- Category: `gradient-based`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: A trim Newton solver combining residual scaling, a condition-number (rcond) check and boundary-clamped backtracking line search

## Cases

### [shahilrozmi/c172s-flight-dynamics-autopilot-lab](../../analyses/shahilrozmi__c172s-flight-dynamics-autopilot-lab.md)

- Evidence: [solveC172sNonlinearTrim.m · solveC172sNonlinearTrim](https://github.com/shahilrozmi/c172s-flight-dynamics-autopilot-lab/blob/e4a6152847aec23a392f9c68ade67b36b33a40ce/solveC172sNonlinearTrim.m)
- Use in training: In initial-episode trim and equilibrium computation, ease condition-number worsening from force/moment unit differences with residual scaling to reduce convergence iterations.
- Pitfalls: In directions clamped at a bound the central-difference width can become 0, so a separate degeneracy check is needed

```
scaled = residual./model.solver.residualScale;
if rcond(jacobian) < 1e-12, error(...); end
step = -jacobian\scaled;
candidate = min(model.solver.upper,max(model.solver.lower,z+factor*step));
```

