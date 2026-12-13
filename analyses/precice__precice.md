# precice/precice analysis

## Overview
A partitioned multiphysics coupling library. It bundles solvers with different meshes and time steps through mapping, coupling schemes and acceleration. commit 11b447d.

## Speed claims
None.

## Techniques
1. **Batched small linear systems (one per team)**: `src/mapping/BatchedRBFSolver.hpp`, `device/KokkosPUMKernels_Impl.hpp` `do_batched_qr`: one Kokkos team per PU-RBF cluster, a pivoted-QR workspace `team_scratch(0)` (2 · maximum cluster size). Only the mesh indexing is on the CPU (boost geometry).
2. **Deciding the team size**: `impl::findTeamSize`: AUTO for OpenMP, and for GPU 2^k of the average cluster size (at least 1 warp, capped by `team_size_recommended`).
3. **Partition-of-unity (PU) localization**: `PartitionOfUnityMapping.hpp`: global RBF → overlapping clusters + normalized weights.
4. **Precomputing the factorization and evaluation matrices**: factorized in the constructor, `computeEvaluationOffline`.
5. **Strict rank decision**: |pivot| > 1e-6·|maximum pivot|.
6. **IQN-ILS quasi-Newton + time-window reuse + QR filter**: `acceleration/BaseQNAcceleration.cpp`, `IQNILSAcceleration.cpp`: residual-difference columns are prepended to the V matrix, columns from the past `timeWindowsReused` windows are kept, dependent columns are removed by the filter, `R c = -Qᵀ r`.

## Use in training
- Batch the small per-environment optimization/linear problems as one per block (shared-memory workspace).
- For interpolation and mapping with a fixed structure, factorize in advance and only apply.

## Sources
- https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/BatchedRBFSolver.hpp
- https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/device/KokkosPUMKernels_Impl.hpp
- https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/acceleration/BaseQNAcceleration.cpp
- https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/acceleration/IQNILSAcceleration.cpp
