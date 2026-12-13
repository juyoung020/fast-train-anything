# srush/GPU-Puzzles — 14 CUDA puzzles + scoring by memory-access count

## Overview
Sasha Rush's CUDA introductory puzzles. In Numba CUDA syntax, solve Map → Zip → Guard → Broadcast → Blocks → Shared → Pooling → Dot → 1D Conv → Prefix Sum → Axis Sum → Matmul. Instead of a real GPU, a Python simulator (lib.py) counts per-thread global and shared memory reads and writes, compares them with a per-puzzle limit, and scores. No performance numbers.

## Speed claims
None (educational).

## Techniques
### 1. Scoring by memory-access count (memory-access-count-scoring, new technique)
- `CudaProblem.score` counts `in_reads / out_writes / shared_reads / shared_writes` per thread and shows them in a "Score (Max Per Thread)" table.
- Meaning: without measuring run time, you can count "how many HBM reads per thread does this design have". A way to check the effect of tiling and smem reuse in advance without a GPU.
- Pitfall: coalescing and bank conflicts are not reflected. The counts may match yet it may be slow in practice.

### 2. smem stencil reuse (shared-memory-stencil-cache)
In the Pooling, 1D Conv and Matmul puzzles, the block input is loaded into smem once and reused by neighboring threads. This is confirmed by Global Reads dropping to 1 in the score table.

## Verification and measurement
`problem.check()` compares against the expected output.

## Training speedup application
- When writing a new kernel, build the access-count model first before writing CUDA (estimated: useful for comparing HBM round trips per thread of simulation grid kernels).

Evidence: https://github.com/srush/GPU-Puzzles/blob/b3c4b237d7f0dc6d82055b753c8ea6e0cbb845eb/lib.py
