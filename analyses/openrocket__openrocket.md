# openrocket/openrocket

- Commit `e91a3a29`, Java, 3.3k stars. Model-rocket aerodynamics (Barrowman) and 6-DOF trajectory simulation.
- relevance: partial: no GPU or batching. CPU single trajectory + thread-pool Monte Carlo + parallel pattern-search optimization.

## Speed claims
| Claim | Source |
|---|---|
| None | — |

## Techniques
### 1. Multi-criteria adaptive dt (`multi-criteria-adaptive-dt`)
- Bottleneck: a small fixed dt gives too many steps, a large dt makes the attitude diverge.
- Location: `AbstractRKSimulationStepper.computeTimeStep`: the minimum of the user dt, the time remaining to the event, the pitch-angle change limit / pitch rate, the roll-angle limit / roll rate, an angular-acceleration-based limit, and the previous dt×1.5. On the rail, dt/5, and rail length/speed/10.
- Pitfall: a heuristic without error estimation. Moved to a batched GPU, per-individual dt differences become branches and tail latency.
- Use in training: for a single-CPU environment, cut the step count with a physical upper-bound dt; for batched RL, use a fixed dt.

### 2. Event-boundary alignment (`event-aligned-step-clamp`)
- `BasicEventSimulationEngine` passes the time to the next event in the event queue as `maxStepTime`, and snaps to that time if it is within dt/20.

### 3. RK6 fixed coefficients (Mechee & Rajihy 2017)
- `RK6SimulationStepper.step`: 7 stages, stage states are a chain of `status.clone()` + mutable coordinates `addScaled`. The attitude sequentially multiplies the quaternion rotation for each k (approximation).

### 4. Reused temporary objects (`scratch-object-reuse`), modification-ID cache invalidation (`modid-cache-invalidation`)
- `mutableCoordA/B/C`; `checkCache` clears the cache only when the rocket's aeroModID/treeModID changes.

### 5. Table-interpolation calculator (`table-interp-search`)
- `LookupTableDragCalculator`: CD is interpolated once from the Mach×AoA CSV, skipping per-component calculation.

### 6. Monte Carlo thread pool (`seeded-independent-run-pool`)
```java
completionService.submit(() -> runTrajectory(source, sample));
Simulation simulation = source.duplicateForIndependentSimulation();
options.setRandomSeed(sample.getSimulationSeed());
results.set(result.sample().getRunNumber() - 1, result);
```
- Collect in completion order → restore in run order, per-sample seeds → reproducible even when parallel. Extensions that are not thread safe are rejected with `isMonteCarloSafe`.

### 7. Speculative parallel optimization (`speculative-parallel-eval-cancel`, `golden-section-1d`)
- `ParallelExecutorCache`: a point→Future map + a value cache, `abort` puts finished ones in the cache and cancels the rest.
- `MultidirectionalSearchOptimizer`: throws reflection, expansion and coordinate search at the same time and cancels the rest if the reflection succeeds (however, the expansion and coordinate-search flags are fixed to false).

## Verification and measurement
- `RungeKuttaSimulationStepperTest`: analytic solution (constant acceleration), **observed convergence order ≥ minimum order**, RK4≈RK6 (1e-6).
- No performance benchmarks.

## Anti-patterns
- Clones objects and creates immutable coordinates at every RK stage: the introduction of a mutable buffer is half-done.
- The attitude is composed by sequentially multiplying per-k rotations: the high-order RK order may not be guaranteed for the attitude (estimated).

## Sources
- https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/AbstractRKSimulationStepper.java
- https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/RK6SimulationStepper.java
- https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/BasicEventSimulationEngine.java
- https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/montecarlo/MonteCarloSimulationRunner.java
- https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/optimization/general/ParallelExecutorCache.java
- https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/optimization/general/multidim/MultidirectionalSearchOptimizer.java
- https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/aerodynamics/AbstractAerodynamicCalculator.java
- https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/test/java/info/openrocket/core/simulation/RungeKuttaSimulationStepperTest.java
