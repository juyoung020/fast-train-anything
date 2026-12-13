# bytedance/flux — communication inside the GEMM kernel (FLUX · Comet)

## Overview
ByteDance Seed's TP/EP communication-overlap library. It modifies the tile scheduler and epilogue of CUTLASS 2.x (sm80/89) and 3.x (sm90) GEMM so that AllGather, ReduceScatter, MoE scatter/gather and all-to-all transposition overlap with the GEMM tile by tile in one kernel. Papers: FLUX (arXiv 2406.06858), Comet (arXiv 2502.19811, MLSys25).

## Speed claims
| Case | torch+nccl | Flux | Condition |
|---|---|---|---|
| AG+GEMM | 16.946 ms | 5.903 ms | L20 x8 PCIe, TP8, M4096 K12288 N49152 fp16 |
| GEMM+RS | 17.664 ms | 5.730 ms | Same |
| MoE layer0 | 4.702 ms | 1.146 ms | H800 x8, TP8, 32E top4 |
| MoE layer1 | 10.452 ms | 1.863 ms | Same |
The documentation itself says the baseline is "naive torch".

## Techniques
1. **Tile rotation starting from my own piece** (`src/ag_gemm/sm90_all_gather_gemm_tile_scheduler.hpp`): `problem_blocks_m_offset` (this rank's starting row) is added to the M tile index given by the persistent tile scheduler, modulo. Own-data tiles are computed first, and remote pieces in arrival order. For multiple nodes, a 4x4 table (`nodes_swizzle`) staggers the starting point per node so they do not converge on the same remote rank.
2. **Chunk-flag spin** (`include/flux/cuda/system_barrier.hpp`): `ld.global.acquire.sys` spin (thread 0 only) + `fence.acq_rel.sys; red.relaxed.sys.global.add`. Copies are done by the copy engine (cudaMemcpy) on another stream, using no SMs.
3. **Epilogue reduce-scatter**: when a tile finishes, the result is remote-stored straight into the owning rank's buffer (separate vectorized version). PCIe uses a dedicated swizzle and ring reduce.
4. **Comet MoE**: layer0 rearranges tiles along the M axis and layer1 along the N axis to bring communication start earlier; in the Hopper persistent warp-specialized kernel, since epilogue remote I/O inserts bubbles into the TMA/MMA pipeline, communication-dedicated CTAs (`gather_rs_ctas`≈26) are horizontally fused.
5. **Tuning**: `--tune` measures the top 5 configurations and prints C++ registration code, fixed as a per-GPU, TP and node configuration file.

## Use in training
In LLM training with TP, replacing the all-gather before column-parallel GEMM and the reduce-scatter after row-parallel GEMM with Flux ops hides communication time behind the GEMM. For MoE, layer0 and layer1 each become one kernel.

## Anti-patterns
- The baseline torch implementation is unoptimized, so the multipliers look large.
- On Hopper, putting remote writes in the epilogue instead breaks the pipeline (separate CTAs are needed).

## Sources
- https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/ag_gemm/sm90_all_gather_gemm_tile_scheduler.hpp
- https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/system_barrier.hpp
- https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/docs/design.md
- https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/docs/performance.md
- https://arxiv.org/abs/2406.06858 , https://arxiv.org/abs/2502.19811
