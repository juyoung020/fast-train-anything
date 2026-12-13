# LuoXueling/MechFoundry

## Overview
A system in which an LLM agent runs geometry generation → load and material assignment → nonlinear neo-Hookean FEM (diffuse Nitsche, non-conforming octree) → shape/topology optimization. The numerical core is `src/warp_wrapper/core/` (NVIDIA Warp kernels + AMGX/JAX-AMG + its own GMG). PR #4 is a textbook of performance optimization.

## Speed claims (PR #4, RTX A6000, measured alternately against main)
| Item | Before → after |
|---|---|
| Forward solve (benchmark subset) | 112 → 12.7 s (about 9x) |
| Preparation | 29.4 → 8.2 s (3.6x) |
| Shape/topology optimization | 236→89 s / 239→92 s (2.6x) |
| Tangent assembly (depth 8) | 1.35 → 0.03 s |
| Peak GPU memory | 11.9 → 4.1 GB |
| GMG vs AMGX | 2–10x per Newton iteration |

## Techniques
1. **Fixed-pattern assembly writing values only** (`fast_assembly.py`): the pattern is built once per mesh from connectivity, and each iteration runs qp→element→gather kernels. The gather sums in a fixed order with one thread per block → no atomics, bit-reproducible, exactly symmetric. Only the upper triangle is computed. Pitfall: value-based zero-block pruning changes the pattern.
2. **Octree GMG** (`gmg.py`): interpolation by grid parity (no point search); the bsr_mm of A_c=RAP is run once as "compact" (symbolic) and then repeated as "masked" (value gather). Chebyshev (block Jacobi) smoothing, eigenvalue estimation with Lanczos, FP64 Cholesky at the densest level.
3. **AMG reuse threshold** (`jax_amg_solver.py` `REBUILD_THRESHOLD=500`), AMGX singleton pool (`amgx_solver.py`).
4. **Cache-key quantization**: lowering the tolerance to 10^k keeps hitting the jaxamg configuration-string cache.
5. **Per-precision tolerances**: f64 1e-6, mixed 2e-4, etc., judged per component (per axis).
6. **DLPack zero-copy interop**: Warp BSR → JAX CSR, values-only GPU gather.
7. **Hybrid tangent**: forward Gauss-Newton, exact adjoint.
8. **Dense table → key search**, skipping rebuilds of invariant steps.
9. Configuration sweep: AMGX selector/smoother/sweep counts chosen by wall clock; SIZE_2 has fewer iterations but is 32% slower.

Use in training: how to reduce the step cost of differentiable physics environments (pattern/value separation, preconditioner reuse, atomic-free determinism) and zero-copy between frameworks.

## Verification and measurement
- fem.integrate comparison, within the noise of 8 reference cases, 884+982 tests, alternating measurement of two trees, `profile_phases` stage timers.

## Anti-patterns
- Choosing a preconditioner from iteration counts alone (SIZE_2), 4.6% position error with a float16 SDF.

## Sources
- https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/fast_assembly.py
- https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/gmg.py
- https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/amgx_solver.py
- https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/jax_amg_solver.py
- https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/condensation.py
- https://github.com/LuoXueling/MechFoundry/pull/4
