# Choose dt as the minimum of several physical limits (`multi-criteria-adaptive-dt`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`, `numerical-drift`
- Repositories: 1

Also known as: Choose dt as the minimum over several physical limits

## Cases

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- Evidence: [core/src/main/java/info/openrocket/core/simulation/AbstractRKSimulationStepper.java · computeTimeStep](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/AbstractRKSimulationStepper.java)
- Use in training: In a CPU single-trajectory sim, converting physical bounds such as a per-step angle-change limit into dt reduces step count versus a fixed small dt. For batched RL, fixed-step-integration is better.
- Pitfalls: It chooses dt only by physical-quantity heuristics without error estimation (embedded RK), so accuracy is not guaranteed
- Pitfalls: dt differs per individual, so moving to GPU batching causes divergence and tail latency

```
dt[2] = maxAngleStep / store.lateralPitchRate;
dt[3] = Math.abs(MAX_ROLL_STEP_ANGLE / rollRate);
dt[4] = Math.abs(MAX_ROLL_RATE_CHANGE / rotAccel.getZ());
dt[7] = 1.5 * store.timeStep;   // never grow by more than 1.5x at once
if (Math.abs(maxTimeStep - timeStep) < minTimeStep) timeStep = maxTimeStep;
```

