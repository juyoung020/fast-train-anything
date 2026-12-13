# google-deepmind/mujoco_mpc (MJPC)

## Overview
MuJoCo real-time MPC. C++ CPU, thread-pool parallel rollouts. Planners: Predictive Sampling, CEM, iLQG, iLQS, gradient, sample_gradient, robust. relevance: partial (model-based teacher and search, CPU parallel rollout pattern).

## Speed claims
None.

## Techniques
1. **Thread-pool rollouts** (`mjpc/planners/sampling/planner.cc::Rollouts`): task Schedule, mjData per `WorkerId` (as many as threads), WaitCount.
2. **partial_sort** to keep only the top candidates.
3. **Time-shift warm start + noise-free sample 0**.
4. **Spline policy parameterization** (`mjpc/spline`).
5. **Derivative skip + interpolation** (`model_derivatives.cc`): `mjd_transitionFD` only at some time points, with A, B, C, D interpolated for the rest (parallel).
6. **Parallel line search** (`ilqg/planner.cc`): log-spaced step candidates rolled out simultaneously.
7. **Riccati backward + boxQP**.

## Use in training
When running ES/MPC teachers on CPU simulation: per-thread state reuse, knot parameterization, and parallel step candidates.

## Sources
- https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/sampling/planner.cc
- https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/model_derivatives.cc
- https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/ilqg/planner.cc
- https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/threadpool.h
