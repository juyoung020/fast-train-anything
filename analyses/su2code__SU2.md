# su2code/SU2

commit `2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf` · LGPL-2.1 · C++/CUDA (MPI, OpenMP, CoDiPack) · relevance: core

## Overview
A multiphysics CFD and shape-optimization suite (discrete adjoint). Since it is a huge repository, `Common/include/parallelization`, `Common/include/linear_algebra`, `Common/src/linear_algebra` (CPU and GPU), `Common/include/toolboxes/graph_toolbox.hpp`, `SU2_CFD/include/solvers/CFVMFlowSolverBase.inl` and `TestCases/` were picked and read.

## Speed claims
No numbers in the repository.

## Techniques: reducing threads and synchronization
### 1. Edge coloring / reducer strategy (graph-coloring-partitions, new technique)
- Bottleneck: thread contention when a finite-volume edge loop scatters fluxes to both endpoints.
- `graph_toolbox.hpp` `colorSparsePattern<Color_t, MaxColors=255, MaxMB=128>(pattern, groupSize, includeOuterIdx, balanceColors)`: greedy coloring, with no shared points among groups of the same color. FVM edges, FEM elements and matrix rows can all be colored.
- `CFVMFlowSolverBase.inl` `HybridParallelInitialization`: if the expected parallel efficiency is < `COLORING_EFF_THRESH`, a reducer (the edge loop stores fluxes in an edge array → the point loop sums with `SumEdgeFluxes` + sets the matrix diagonal), and with a reducer it is forced to 1 color. In the discrete adjoint the reducer is expensive, so coloring is kept even by reducing the group size. Whether each MPI rank used it, the minimum efficiency and the maximum number of colors are reduced and printed.
- Pitfall: color balancing worsens locality (default false).

### 2. Atomic compare reduction (atomic-compare-minmax, new technique)
`omp_structure.hpp` `atomicMax/atomicMin`: OpenMP 5.1 `atomic compare`; unsupported, non-arithmetic (AD) types and the nvcc host pass use critical. `atomicAdd` also uses atomic for arithmetic types.

### 3. Chunked computation (chunked-static-schedule, new technique)
`computeStaticChunkSize(total, threads, maxChunk)`, `parallelCopy/parallelSet` static 2048.

## Techniques: CPU numerics
### 4. Portable SIMD (portable-simd-wrapper, new technique)
`vectorization.hpp` `Array<Scalar, N>`: aligned arrays + expression templates. In reverse-mode AD, N=1 ("larger sizes increase the pre-accumulation time with no performance benefit").

### 5. Mixed-precision linear solve (mixed-precision-refinement)
`code_config.hpp` `su2mixedfloat = float` (USE_MIXED_PRECISION). `CSysSolve.hpp` converts precision with `LinSysSol_tmp.PassiveCopy`.

### 6. Krylov recycling (krylov-subspace-recycling, new technique)
`CSysSolve.cpp` `FGCRODR_LinSolverImpl`, deflation size = `Linear_Solver_Restart_Deflation`. Deflation is reset when the workspace is shared with FGMRES.

## Techniques: GPU (`Common/src/linear_algebra/CSysMatrixGPU.cu`)
### 7. Several rows per block (batched-rows-per-block-spmv, new technique)
With nVar≈4~6, one block per row leaves most of a warp idle and occupancy stalls before the DRAM bandwidth limit → target 128 threads, `rowsPerBlock = 128 / nVar`, `threadIdx → (row, var)`. Applying Jacobi uses the same mapping, taking the coalescing stride from nVar² to nVar.

### 8. Colored ILU + level triangular solve (colored-iterative-ilu-level-trsv, new technique)
Factorization: one launch per independent-set color of the dependency graph, converging to the exact fixed point over several sweeps. Triangular solve: exact in one pass in level order. One row = one block, shared memory.

### 9. CUDA Graph update (cuda-graph-capture)
`cudaStreamBeginCapture(aux_stream)` the ILU sweep sequence, and if `InstantiateOrUpdateGraph` has the same topology only the arguments are swapped with `cudaGraphExecUpdate` (a comment says instantiating every time is more expensive than a launch).

### 10. int8 quantized SpMV (int8-block-quantized-spmv, new technique)
Per-row uint8 scales + int8 values, `EncodeQuantRow` shared between CPU and GPU, unpacking 4 at a time.

### 11. Type restriction for GPU entry (gpu-capability-type-gate, new technique)
`SU2_ENABLE_CUDA_KERNELS` = CUDA && !forward AD; types active in reverse-mode AD stay on the host.

## Verification and measurement
- `TestCases/TestCase.py`: compares the last iteration's test_vals against tol (separate values for aarch64), serial/parallel/hybrid/AD regressions.
- MMS: `Common/include/toolboxes/MMS/*`.
- Tracy zones (`SU2_ZONE_SCOPED`).

## Anti-patterns
- `cudaStreamSynchronize` for zone instrumentation on every GPU function: it gains instrumentation accuracy but loses host-device overlap (recommend separating it from the production path, estimated).

## Sources
- https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/toolboxes/graph_toolbox.hpp
- https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/SU2_CFD/include/solvers/CFVMFlowSolverBase.inl
- https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/parallelization/omp_structure.hpp
- https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/parallelization/vectorization.hpp
- https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/code_config.hpp
- https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/src/linear_algebra/CSysSolve.cpp
- https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/src/linear_algebra/CSysMatrixGPU.cu
- https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/TestCases/TestCase.py
