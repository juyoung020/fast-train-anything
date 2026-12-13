# NVIDIA/cutlass analysis

## Overview
CUDA C++ template library for GEMM, convolution and attention. CuTe (layout algebra) from CUTLASS 3, Python CuTe DSL from 4. The original implementation of kernels using Hopper/Blackwell warp specialization, TMA, wgmma and tcgen05, and FlashAttention-3, DeepGEMM, ThunderKittens and QuACK follow this design. Commit read: `4c30781`.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| "nearly optimal utilization of peak theoretical throughput" | README.md | Numbers only in figures (H100 3.5.1, SM100 3.8) |

## Techniques (in register/memory hierarchy order)
1. **Hierarchical tile loops** (`media/docs/cpp/efficient_gemm.md`): CTA tile (one main-loop iteration = 1 stage, not unrolled) → warp tile (CtaTileK fully unrolled) → MMA instruction. The accumulator takes more than half of the registers → occupancy is low, so latency is hidden by pipelining.
2. **Swizzled smem layout** (`include/cute/swizzle.hpp::Swizzle::apply`): `offset ^ ((offset & yyy_msk) >> shift)`. sm80 samples use `Swizzle<3,3,3>`. Removes bank conflicts without padding and matches the TMA/wgmma hardware swizzle (128B etc.).
3. **cp.async multistage pipeline + ldmatrix + mma.sync** (`examples/cute/tutorial/sgemm_sm80.cu`): 128-bit asynchronous copy with `SM80_CP_ASYNC_CACHEALWAYS<uint128_t>`, waiting for just one stage with `cp_async_wait<K_PIPE_MAX-2>()`, `SM75_U32x4_LDSM_N` (ldmatrix x4), `SM80_16x8x16` MMA. The best path on RTX 30/40 class.
4. **Hopper TMA + wgmma main loop** (`collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp`):
   ```cpp
   pipeline.producer_acquire(smem_pipe_write);
   copy(tma_load_a.with(*tma_barrier, mcast_mask_a), tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,write_stage));
   ...
   pipeline.consumer_wait(smem_pipe_read, barrier_token);
   warpgroup_arrive(); cute::gemm(...); warpgroup_commit_batch();
   warpgroup_wait<K_PIPE_MMAS>();   // leave one wgmma in flight
   pipeline.consumer_release(smem_pipe_release);
   ```
   TMA descriptor prefetch, and cluster multicast masks load into neighboring CTAs in one go.
5. **Warp-specialized ping-pong** (`kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp`): 1 producer WG + 2 consumer WGs. `math_wg_order_barrier` alternates the MMA and epilogue of the two consumers → one uses the tensor cores during the other's epilogue. The cooperative form splits one tile between the two consumers along M (less register pressure, larger tile).
6. **Register reallocation**: producer `warpgroup_reg_dealloc<40>`, consumer `warpgroup_reg_alloc<232>` (24/240 under heavy pressure).
7. **Persistent kernel + tile scheduler** (`sm90_tile_scheduler.hpp`): as many CTAs as SMs, tiles traversed with `fetch_next_work`. L2 reuse through the raster order (AlongM/N) and `log_swizzle_size`.
8. **Stream-K / split-K** (`sm90_tile_scheduler_stream_k.hpp`): K iterations are distributed evenly across SMs, with a fixup reduction (or a separate reduction unit) for boundary tiles. With splits>1 it is classic split-K.
9. **Epilogue fusion EVT** (`epilogue/fusion/operations.hpp`): `LinCombPerRowBiasEltActAux` etc.: alpha, beta, bias, activation and auxiliary outputs directly from the accumulator.
10. **PDL**: a hint at the last tile to start the next kernel early with `launch_dependent_grids()`.

## Verification and measurement
- `cutlass_profiler`: 10 warmups by default, iteration/time specification, comparison against verification providers such as cuBLAS.
- `test/unit/gemm/device` per-device unit tests.

## Anti-patterns
- Passing the ordering barrier without waiting for TMA store completion (store_tail) overwrites smem (code comment).
- It fails if the total of register reallocation exceeds the SM limit.

## Use in training
- Pin training GEMM shapes by comparing ping-pong, cooperative and Stream-K with cutlass_profiler.
- Fuse Linear+bias+activation with an EVT epilogue.
- Custom kernels (simulation steps, loss computation) can also borrow the "load warp + compute warp + multistage smem ring + mbarrier" structure as is.

## Sources
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/efficient_gemm.md
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cute/swizzle.hpp
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/examples/cute/tutorial/sgemm_sm80.cu
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/epilogue/fusion/operations.hpp
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/profiler.md
