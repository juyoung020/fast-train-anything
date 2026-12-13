# leggedrobotics/foci

## Overview
Code that optimizes trajectories on a Gaussian-splat map. The collision cost is computed with a Warp GPU kernel and connected to IPOPT through a CasADi Callback. The evidence of measurement is left in comments, so the lesson about GPU reduction is clear.

## Speed claims
| Item | Value | Condition |
|---|---|---|
| Materialize + reduction vs atomic accumulation | about 19× | num_points=1, about 570k obstacles |
| FP64 accumulator | gradient spread between runs 5.1e-6 → 1.5e-14 | 2e5 obstacles, 7 body points |

## Techniques
- **materialize-then-reduce-over-atomics** (`kernel_jacobian_static`)
  - Previous approach: all threads did `atomic_add` to the same address.
  - New approach: each thread writes into its own unique (m,n) cell, and they are merged with `wp.utils.array_sum(axis=1)`.
  - The buffer is 6.5 MB for 1 point and 160 MB for 25 points. It says that if the buffer gets larger, one should split into chunks rather than return to atomics.
- **fp64-accumulator-fp32-terms**
  - Term computation is in FP32 and only accumulation is in FP64.
  - A gradient jitter of about 5e-6 from FP32 accumulation stalled the IPOPT line search near a tolerance of 1e-3.
- **hoist-invariant-precompute**: for static obstacles, the covariance convolution, det and inv are precomputed and hoisted.
- **gpu-kernel-in-solver-callback**: `BaseConvolutionFunctor` (cas.Callback) connects the GPU kernel to IPOPT.
- **minvo-hull-spline-constraints**: constraints are imposed with the MINVO convex hull in `problem.py`.

## Verification and measurement
There are benchmarks (`src/benchmark`, `docs/results.csv`) comparing with CHOMP and STOMP.

## Anti-patterns
The previous approach of atomic accumulation to the same address was 19x slower.

## Use in training
- When aggregating losses or rewards on the GPU, put an intermediate buffer and reduce instead of using atomics.
- Values passed to a deterministic optimizer are accumulated in FP64.
- Unchanging environment constants are uploaded only once at reset.

## Sources
- https://github.com/leggedrobotics/foci/blob/0e38d7e253fd93650307457ca50270d76b497340/src/environment/convolution.py
- https://github.com/leggedrobotics/foci/blob/0e38d7e253fd93650307457ca50270d76b497340/src/optimization/solver.py
- https://github.com/leggedrobotics/foci/blob/0e38d7e253fd93650307457ca50270d76b497340/src/optimization/problem.py
