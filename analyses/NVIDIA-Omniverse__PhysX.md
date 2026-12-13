# NVIDIA-Omniverse/PhysX — PhysX SDK GPU solver

## Overview
The physics engine source used by Isaac Sim/Lab and Omniverse (BSD-3). The GPU parts are `gpusolver` (23 .cu), `gpunarrowphase` (48), `gpusimulationcontroller` (24), `gpuarticulation` (6), `gpubroadphase`. Read with a focus on the rigid-body PGS/TGS solver.

## Speed claims
No numbers in the repository.

## Techniques
### 1. Graph-coloring partitions (graph-coloring-partitions)
- Constraints that share no body are grouped into partitions. Inside a partition: parallel, no atomics; between partitions: sequential (`solveBlockPartition(…, partitionIndex)`).
- The CPU-side `PxgIncrementalPartition` updates **incrementally**: a 32-bit bitmap per body (32 partitions per slab), next/previous partitions found with `PxLowestSetBit`, and only added or removed pairs are updated.
- Edge slabs are aligned so they do not cross cache lines (`allocateSlab`).

### 2. AoSoA 32 batch (aosoa-batch32)
```cpp
PX_ALIGN(128, PxReal  invMass0D0[32]);
PX_ALIGN(256, float4  lin0XYZ_minImpulse[32]);   // 512 B
```
One warp = one batch, lane i = element i → each field access is a 128B-aligned contiguous access.

### 3. float4 packing (float4-pack-spare-lane)
vec3 + a scalar in one float4 (`lin0XYZ_minImpulse`, `ang0XYZ_resp0`) → one 16B vector load.

### 4. L1-bypassing loads (cache-hint-loads)
`Pxldcg = __ldcg`, `Pxstcg = __stcg` (L2 only). The body velocity pool is updated by other blocks and the next partition, so this avoids the risk of stale L1 values and prevents L1 pollution by streaming data. The velocity pool is also in blocks of 32 (`ComputeAverageBodyBatchStartIndex: 2*(i & ~31) + (i & 31)`), with lin/ang stored interleaved at a stride of 32.

### 5. Mass-splitting reference count (mass-splitting-reference-count)
Active slabs are marked as bits with `atomicOr` → counted with `__popc` into `invMass *= ref`. Averaging when multiple slabs solve the same body at the same time.

### 6. Other
- `__launch_bounds__(SOLVE_BLOCK_PARTITION, 8)`, radix sort is `(RADIX_SORT, 1)`. launch_bounds on the main solver kernel is commented out.
- Copy the descriptor struct into shared memory at kernel start.
- Exchange two vec3 with warp shuffles (`__shfl_sync` 6 times).

## Use in training
When writing a contact-heavy GPU simulation yourself: (1) constraint coloring → remove atomics, (2) 32-wide AoSoA batches, (3) float4 packing, (4) ldcg/stcg for state shared between blocks.

## Sources
- https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverMultiBlock.cu
- https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverBlock.cuh
- https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/include/PxgSolverConstraintBlock1D.h
- https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/PxgConstraintPartition.cpp
- https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpucommon/include/PxgIntrinsics.h
- https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpucommon/src/CUDA/radixSortImpl.cu
