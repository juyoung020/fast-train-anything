# openxla/xla — HLO compiler (GPU backend focus)

Commit `24504bfad0744d7f5f016ff038c5ba0ce31a0c60`. Read parts of `xla/backends/gpu` and `xla/hlo/transforms`.

## Overview
The common backend of JAX, TF and PyTorch/XLA. Key points from a training viewpoint: cost-model-based fusion, analytic pruning of the Triton GEMM search space, hiding distributed-training communication (latency-hiding scheduler, collective pipeliner), rematerialization, command buffers.

## Speed claims
No official numbers in the code.

## Techniques

### 1. Cost-model priority fusion (`cost-model-priority-fusion`)
`priority_fusion.cc`: fuses starting from the largest gain, using as priority the `time_unfused - time_fused` obtained when a producer is fused into all its consumers, and recomputes the priorities of the fused node and its operands. If negative, do not fuse. Computation is asynchronous on a thread pool + cache.

### 2. Analytic roofline model (`roofline-analysis`)
`gpu_performance_model_base.cc`:
- The first read is from DRAM; a re-read gets 2.5x bandwidth if the working set is smaller than L2, and a further 8x if smaller than the sum of the L1s.
- `total time = compute + memory - min(compute, memory)×0.95` (assuming almost full overlap).
- Launch overhead 1 µs. For uncoalesced reads, `coalescing_analysis.cc` estimates outliers relative to the transaction count from the indexing map and subtracts bandwidth.
- Use in training: before optimizing a kernel, estimate with bytes/FLOPs → compare with measurement to judge the remaining room.

### 3. Triton GEMM search-space pruning (`analytic-search-space-pruning`)
`dot_search_space.cc`:
```cpp
max_elements_per_cta = registers_per_block_limit() * 32 / compute_bitwidth_;
max_tile.lhs_dim = PreviousPowerOfTwo(std::sqrt(max_elements_per_cta)); // close to square
// the optimal wgmma instruction shape 64x256 → make the RHS side large
desired_warps_per_scheduler = round(kMax - (AI/ridge) * (kMax - kMin)); // the more memory bound, the more warp oversubscription
stages = min({ceil(K/BK), smem_limit/BK, kMaxWarpsPerScheduler}); // stages stand in for oversubscription
```
- If the number of output tiles < the desired number of CTAs, compromise toward occupancy (`ShouldOptimizeForOccupancy`).
- Pitfalls: a workaround for the num_stages=2 bug, num_warps a multiple of 4.

### 4. Horizontal fusion (`launch-coalescing`)
Merges independent small kernels into one. Upper bound on the total kernel arguments.

### 5. Latency-hiding scheduler (`latency-hiding-scheduler`)
Places computation between the start and done of asynchronous communication, and tracks memory pressure with `MemoryPressureTracker`. Latency estimation uses a SoL (speed-of-light) model.

### 6. Collective pipeliner (`collective-pipeliner-next-iter`)
In a layer loop, pushes the all-reduce to the next iteration so it overlaps with the whole computation of the next layer (peel one iteration).

### 7. Double-buffer unroll by 2 (`loop-unroll-double-buffer`)
Unrolls a loop with a known trip count by 2 (peeling the first iteration if odd) to double-buffer between iterations.

### 8. Rematerialization (`rematerialize-to-peak-memory`)
Recompute when the total of live values exceeds the limit. Running it after CSE is ineffective → just before code generation.

### 9. Command buffers (`cuda-graph-capture`)
Converts a sequence of thunks into a CUDA Graph.

## Verification and measurement
HLO text FileCheck tests, element-wise operation time table generation with `hlo_op_profiler`.

## Anti-patterns
No CSE after rematerialization.

## Sources
- https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/transforms/fusion/priority_fusion.cc
- https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.cc
- https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/analysis/cost_model/coalescing_analysis.cc
- https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/core/autotuner/triton/dot_search_space.cc
- https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/hlo/transforms/collectives/collective_pipeliner.h
- https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/transforms/double_buffer_loop_unrolling.h
- https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/hlo/transforms/hlo_scheduling/latency_hiding_scheduler.h
- https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/hlo/transforms/simplifiers/hlo_rematerialization.h
