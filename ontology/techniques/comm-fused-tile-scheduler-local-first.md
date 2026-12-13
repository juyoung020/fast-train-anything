# Rotate AllGather+GEMM tile order to start from the local rank's shard (arrival order = compute order) (`comm-fused-tile-scheduler-local-first`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `gpu-idle`
- Repositories: 2

Also known as: AG+GEMM tile swizzle (starting from own rank/node shards)

## Cases

### [ByteDance-Seed/Triton-distributed](../../analyses/ByteDance-Seed__Triton-distributed.md)

- Evidence: [python/triton_dist/kernels/nvidia/ag_gemm_threadblock_swizzle.py · threadblock_swizzle_allgather_gemm_kernel](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/python/triton_dist/kernels/nvidia/ag_gemm_threadblock_swizzle.py)
- Use in training: Same idea as Flux's CUTLASS version, in Triton.

### [bytedance/flux](../../analyses/bytedance__flux.md)

- Evidence: [src/ag_gemm/sm90_all_gather_gemm_tile_scheduler.hpp · Sm90AGKernelTileScheduler::get_current_work](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/ag_gemm/sm90_all_gather_gemm_tile_scheduler.hpp), [src/gemm_rs/tile_scheduler/threadblock_swizzle.hpp · ThreadblockSwizzleStreamKRankOffset::get_tile_offset](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/gemm_rs/tile_scheduler/threadblock_swizzle.hpp), [src/ag_gemm/all_gather_swizzle.hpp · nodes_swizzle](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/ag_gemm/all_gather_swizzle.hpp)
- Effect: claim: AG+GEMM 16.946ms→5.903ms(L20, TP8); source: docs/performance.md; conditions: M=4096,K=12288,N=49152 fp16
- Use in training: In the first QKV/MLP GEMM of TP training, instead of waiting for all-gather in a separate kernel, compute local-shard tiles first to hide remote shard arrival.
- Pitfalls: If M is not a multiple of world_size x tile M, boundary tiles span two ranks' data and must wait on both flags (data_chunk_id_start != end path)
- Pitfalls: Multi-node uses a table up to 4 nodes and a formula beyond — the key is staggering so nodes do not pile onto the same remote rank

```
new_M_idx = (M_idx + scheduler_params.problem_blocks_m_offset)
            % scheduler_params.problem_blocks_m;
// multi-node - nodes_swizzle[nnodes/2].swizzle[node_id*nnodes+local_id]
//   4x4 table {0,3,2,1, 1,0,3,2, ...} staggers each node's start point
```

