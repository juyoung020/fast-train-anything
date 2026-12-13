# Reuse the derivative returned for step diagnostics as the RK4 first stage (k1), removing a duplicate RHS evaluation (`reuse-diagnostic-as-rk-stage`)

- Category: `kernel-structure`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Reuse the derivative returned during step-diagnostic output computation as the first RK4 stage (k1) to remove duplicate RHS evaluation

## Cases

### [shahilrozmi/c172s-flight-dynamics-autopilot-lab](../../analyses/shahilrozmi__c172s-flight-dynamics-autopilot-lab.md)

- Evidence: [simulateC172sNonlinearAutopilot.m · simulateC172sNonlinearAutopilot](https://github.com/shahilrozmi/c172s-flight-dynamics-autopilot-lab/blob/e4a6152847aec23a392f9c68ade67b36b33a40ce/simulateC172sNonlinearAutopilot.m)
- Use in training: Merge the aerodynamic and acceleration evaluation used for observations, rewards and diagnostics in RL environments with the integrator's first stage (k1) into one RHS call, cutting physics calls per step by 20% (inferred).
- Pitfalls: If controller state or environment input changes between the diagnostic computation and the k1 evaluation, k1 is invalidated

```
% Retain the derivative returned with the diagnostic calculation. This
% is the RK4 k1 evaluation at the same state, supervisor and environment,
% so recomputing it below only repeats the complete nonlinear plant RHS.
[k1,diagnostic] = closedLoopDerivative(z,supervisor,delay,wind,gust,model);
```

