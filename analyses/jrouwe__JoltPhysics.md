# jrouwe/JoltPhysics — multicore CPU rigid-body physics

## Overview
C++ physics for AAA games. Not a GPU port but a reference on "how to use the CPU fully" (lock-free job system, parallel splitting of large islands, SIMD math, determinism).

## Speed claims
No numbers in the repository (external PDF).

## Techniques
1. **Lock-free job queue** (`Core/JobSystemThreadPool.cpp`): a Michael-Scott queue, with nodes from a fixed freelist (memory stays valid even when deleted), a counter in the 64-bit pointer → ABA prevention. A semaphore `Release(min(nJobs, nThreads))` wakes only as many as needed.
2. **Large-island splitting** (`Physics/LargeIslandSplitter.cpp`): constraints are split into body-disjoint splits, bundles of (split, iteration, item) in the atomic `uint64 mStatus` → batch acquisition with `fetch_add(cBatchSize)`. First check with a plain load (to avoid atomic overuse and counter overflow). The rest is a non-parallel split.
3. **SIMD Vec4** (`Math/Vec4.inl`): one source for SSE4.1/AVX/NEON/RVV, `_mm_fmadd_ps` / `vfmaq_f32`, exact cross products with FMA (error-term correction).
4. **Determinism and scalability measurement** (`Docs/PerformanceTest.md`): state hash, `-validate_hash`, comparing per-step state records, automatic sweep over threads 1..N.

## Use in training
CPU vectorized environments: lock-free queue + wake only as many as needed + thread-count sweep. For a single scene with many contacts, split-coloring parallelism.

## Sources
- https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Core/JobSystemThreadPool.cpp
- https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Physics/LargeIslandSplitter.cpp
- https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Physics/LargeIslandSplitter.h
- https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Math/Vec4.inl
- https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Docs/PerformanceTest.md
