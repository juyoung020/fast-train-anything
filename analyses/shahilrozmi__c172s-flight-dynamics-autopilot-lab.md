# shahilrozmi/c172s-flight-dynamics-autopilot-lab analysis

## Overview
A research lab that runs a 13-state quaternion nonlinear C172S aircraft model and a 13-state autopilot (26 states in total, 58 public signals) in parallel as a MATLAB reference implementation and an independent Simulink model, focusing on backend equivalence and regression verification. Rather than numerical optimization or parallelization, what stands out is the dual-backend verification system and the performance cost of defensive code in the hot loop. relevance: partial.

## Speed claims
| Backend | quick-demo wall-clock time | Max absolute error (58 signals) | Source |
|---|---:|---:|---|
| MATLAB reference | 33.37 s | Baseline | `README.md` |
| Simulink independent model | 2.13 s (15.7x) | 5.00e-12 | `README.md` |

## Techniques
- **Dual-backend 58-signal equivalence verification (`reference-parity-test`)**: `compareC172sNonlinearAutopilotBackends.m` verifies not only the maximum absolute error (`<= 3.0e-7`) of 26 state, 7 control and 25 diagnostic signals but also the exact match of discrete signals such as mode and saturation (`isequal`).
- **Sharing the diagnostic computation and the RK4 `k1` (`reuse-diagnostic-as-rk-stage`)**: `simulateC172sNonlinearAutopilot.m` receives the derivative `k1` together from the `closedLoopDerivative` call needed to record step diagnostics and reuses it as the first RK4 stage, cutting RHS calls per step from 5 to 4.
- **Lazy auxiliary computation (`lazy-auxiliary-compute`)**: `c172sRigidBody6DofEom.m` computes auxiliary structures such as energy and angular momentum only when `if nargout > 1`.
- **Scaled bounded Newton trim (`scaled-bounded-newton-linesearch`)**: `solveC172sNonlinearTrim.m` solves the nonlinear trim stably with residual scaling, a `rcond < 1e-12` condition-number check, and a bounded-clamping backtracking line search (`0.5^k`).

## Verification and measurement method
28 regression gates (`runAllNonlinearAutopilotChecks.m`), 57 lab audits, 8 backend audits, a SHA-256 file-integrity manifest, and a MATLAB-Simulink 58-signal cross verification (`4.55e-13`~`5.00e-12`).

## Anti-patterns
- **Overuse of defensive verification inside the hot loop (`c172sRigidBody6DofEom.m`)**: at every RK4 stage it repeats `validateattributes` 6 times, the `isfield` loop, `norm(I-I.','fro')`, the `chol(I)` positive-definiteness check, and the `I \ (...)` linear solve. Not hoisting the constant-model verification and the `inv(I)` computation into a single initialization is a large cause of the MATLAB 33.37 s latency (estimated).
- **Row-direction writes to a column-major array (`simulateC172sNonlinearAutopilot.m`)**: like `result.plantState(k,:) = ...`, putting the time axis as the first dimension does a non-contiguous memory write every step.

## Sources
- https://github.com/shahilrozmi/c172s-flight-dynamics-autopilot-lab/blob/e4a6152847aec23a392f9c68ade67b36b33a40ce/README.md
- https://github.com/shahilrozmi/c172s-flight-dynamics-autopilot-lab/blob/e4a6152847aec23a392f9c68ade67b36b33a40ce/c172sRigidBody6DofEom.m
- https://github.com/shahilrozmi/c172s-flight-dynamics-autopilot-lab/blob/e4a6152847aec23a392f9c68ade67b36b33a40ce/simulateC172sNonlinearAutopilot.m
- https://github.com/shahilrozmi/c172s-flight-dynamics-autopilot-lab/blob/e4a6152847aec23a392f9c68ade67b36b33a40ce/compareC172sNonlinearAutopilotBackends.m
- https://github.com/shahilrozmi/c172s-flight-dynamics-autopilot-lab/blob/e4a6152847aec23a392f9c68ade67b36b33a40ce/solveC172sNonlinearTrim.m
