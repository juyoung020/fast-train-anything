# idaholab/raven

## Overview
INL's UQ and optimization framework, which runs external simulation codes as black boxes. There are two things to see regarding training speedup.
- A lock-contention fix in the evaluation job scheduler (JobHandler)
- Gradient estimation and convergence checks that save evaluations

## Speed claims
None. There are no numeric performance claims.

## Techniques
- **per-job-event-instead-of-polling** (`JobHandler.py`, `__jobEvents`)
  - Original problem: N≈100 evaluation threads of EnsembleModel called `isThisJobFinished()` with busy waiting. Each call took `__queueLock`.
  - Result: the single polling thread was starved and could not run `cleanJobQueue`, so jobs could not move to the finished state and it hung permanently.
  - Fix: create a `threading.Event` per job. The waiting side only does `wait()`, and the completion side calls `set()`.
  - Effect: the lock vanished from the waiting path.
- **bounded-queue-backpressure**: limit the waiting-queue length with `maxQueueSize`. But leave slack so workers are not starved.
- **spsa-single-perturbation-gradient**: `SPSA.chooseEvaluationPoints` uses only one random direction drawn from the unit sphere. So the gradient is estimated with 2 evaluations regardless of dimension.
- **gradient-history-step-adapt**: multiply the step by ×1.25 if the gradient direction persists and divide by 1.15 if it flips.
- **layered-termination-criteria**: three layers of convergence conditions.
  - Gradient, objective and step-size criteria
  - persistence: a condition must be satisfied several times in a row to count as converged
  - terminateFollowers: trajectories overlapping at the same point are terminated
- **optional-ray-remote-decorator**: runs remotely if Ray is available, otherwise falls back to a direct call.

## Verification and measurement
A `rook/` regression harness compares gold output with CSV and XML.

## Anti-patterns
- BayesianOptimizer is fixed to `self.batch = 1` (FIXME: parallel EI). Parallel resources sit idle.
- The case of a busy-wait poll holding a lock and hanging is itself the lesson.

## Use in training
A combination to use when searching reward coefficients or hyperparameters with expensive evaluations.
- Gradient estimation: SPSA
- Step control: adaptive step
- Convergence check: persistence
- Evaluation worker synchronization: Event instead of polling

## Sources
- https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/JobHandler.py
- https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/Optimizers/gradients/SPSA.py
- https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/Optimizers/stepManipulators/GradientHistory.py
- https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/Optimizers/GradientDescent.py
- https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/Optimizers/BayesianOptimizer.py
