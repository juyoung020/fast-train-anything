# Prune the GEMM tile search space by register capacity (max output tile), shared memory (max K tile, stages), and ridge point vs arithmetic intensity (warp count) (`analytic-search-space-pruning`)

- Category: `autotuning`
- Bottleneck: `developer-time`, `low-occupancy`, `register-pressure`
- Repositories: 2

Also known as: Filter MMA schedule candidates by alignment, thread distributability and shared-memory usage (incl. multi-buffering) before selecting / Prune the GEMM tile search space by register capacity (max output tile), shared memory (max K tile and stages) and the ridge point of arithmetic intensity (warp count) to cut measurement candidates

## Cases

### [iree-org/iree](../../analyses/iree-org__iree.md)

- Evidence: [compiler/src/iree/compiler/Codegen/Common/GPU/GPUHeuristics.cpp · calculateOperandsSharedMemoryUsedInBytes / isScheduleAligned / isValidMMASchedule](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/compiler/src/iree/compiler/Codegen/Common/GPU/GPUHeuristics.cpp)
- Use in training: When choosing kernel tiles, first bound shared memory = (BM·BK + BN·BK)·bytes·stages
- Pitfalls: Multi-buffering multiplies shared-memory usage by stage count — must be included for occupancy predictions to hold

```
int64_t lhsSharedMemoryUsed = tileM * tileK * lhsBitwidth;
int64_t rhsSharedMemoryUsed = numRhs * tileN * tileK * rhsBitwidth;
// In direct load mode, ROCDLPrefetchSharedMemoryPass multi-buffers shared
```

### [openxla/xla](../../analyses/openxla__xla.md)

- Evidence: [xla/backends/gpu/core/autotuner/triton/dot_search_space.cc · TritonDotFusionSearchSpace::GetMaxOutputTile / GetMaxNumStages / ShouldOptimizeForOccupancy](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/core/autotuner/triton/dot_search_space.cc)
- Use in training: When tuning hand-written GEMM and attention kernels, first compute the upper bounds from register and shared-memory limits to cut search candidates to a few dozen
- Pitfalls: num_stages=2 is filtered out for a specific bug (b/456723426), and num_warps only in multiples of 4
- Pitfalls: If the output tile count is below the desired CTA count, it sacrifices compute efficiency and picks occupancy

```
max_elements_per_cta = registers_per_block_limit() * 32 / compute_bitwidth_;
// square-ish tiles ... For wgmma the optimal instruction shape is 64x256
max_tile.lhs_dim = PreviousPowerOfTwo(std::sqrt(max_elements_per_cta));
// Memory-bound dots benefit from higher warp oversubscription ...
desired_warps_per_scheduler = round(kMax - ratio * (kMax - kMin));
// Number of stages is basically a replacement for oversubscription
stages = min({available_stages, stage_limit, kMaxWarpsPerScheduler});
```

