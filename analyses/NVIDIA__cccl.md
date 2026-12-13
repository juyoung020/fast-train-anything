# NVIDIA/cccl analysis

## Overview
Unified CUB, Thrust and libcu++ repository. CUB is the standard for GPU parallel primitives (scan, reduce, radix sort, histogram, select). Commit read: `4733e10`.

## Speed claims
No numbers in the text (nvbench results are outside the repository).

## Techniques
1. **Decoupled look-back single-pass scan** (`agent/single_pass_scan_operators.cuh`): tile states INVALID(99)/PARTIAL(100)/INCLUSIVE(101). The 32 lanes of a warp look at 32 preceding tiles simultaneously (`ProcessWindow`), moving the window back by 32 until an INCLUSIVE appears.
   ```cpp
   while (__all_sync(0xffffffff, predecessor_status != SCAN_TILE_INCLUSIVE)) {
     predecessor_idx -= warp_threads; ProcessWindow(...);
     exclusive_prefix = scan_op(window_aggregate, exclusive_prefix);
   }
   ```
2. **Backoff delay**: per-architecture tuning constants such as `fixed_delay_constructor_t<628,520>`, exponential and jitter variants, `__nanosleep`.
3. **Warp reduction**: hardware instruction if `redux.sync` is supported, otherwise shuffle.
4. **BlockLoad/BlockExchange**: striped ↔ blocked transpose, vectorized-load variant.
5. **Tuning policy table + nvbench**.

## Verification and measurement
`cub/test`(Catch2), `cub/benchmarks`(nvbench).

## Anti-patterns
- Look-back assumes the block execution order → the tile number must be obtained with a dynamic atomic (using a static blockIdx risks deadlock).

## Use in training
GAE and discounted returns (reverse scan), compaction of terminated entities and reward sums use CUB block/device primitives. In-GPU flag waiting uses nanosleep backoff.

## Sources
- https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/agent/single_pass_scan_operators.cuh
- https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/device/dispatch/tuning/tuning_scan.cuh
- https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/warp/specializations/warp_reduce_shfl.cuh
- https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/block/block_load.cuh
