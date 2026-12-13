# 1 memory warpgroup + 2 compute warpgroups; compute threads split RHS columns and share LHS, accumulators created only inside compute_context (`warp-specialized-pingpong`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `latency-bound`, `register-pressure`, `tensor-core-underuse`
- Repositories: 5

Also known as: 1 memory thread (warpgroup) + 2 compute warpgroups; compute threads split RHS columns sharing the same LHS; accumulators created only inside compute_context / 1 producer warpgroup (TMA loader) + 3 consumer warpgroups, multistage K/V buffers on a semaphore (mbarrier) ring / FA3 producer warp (TMA) + 2-3 consumer warpgroups, named barriers alternate GEMMs between warpgroups (softmax overlaps the other's GEMM) / Warp specialization - TMA producer warpgroup + 2 wgmma consumer warpgroups, ping-pong (different tiles, epilogue overlapped with MMA) / tl.range(..., warp_specialize=True) - compiler automatic warp specialization (split into load/MMA/softmax)

## Cases

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- Evidence: [hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp · warp_scheduler_barrier_sync / warp_scheduler_barrier_arrive](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp)
- Use in training: For fused kernels with slow non-matmul ops like exponentials (MUFU), alternate warpgroups so tensor cores never idle
- Pitfalls: UseSchedulerBarrier is on only for FP16 headdim<=128 / FP8 headdim>=128 - hurts outside those conditions

```
int const next_WG = NumMmaWarpGroups == 2 ? 1 - cur_WG : (cur_WG < NumMmaWarpGroups - 1 ? cur_WG + 1 : 0);
cutlass::arch::NamedBarrier::arrive(2 * NumThreadsPerWarpGroup, WarpSchedulerWG1 + next_WG);
```

### [HazyResearch/ThunderKittens](../../analyses/HazyResearch__ThunderKittens.md)

- Evidence: [kernels/attention/mha_h100/mha_h100.cu · attend_ker (CONSUMER_WARPGROUPS=3, k_smem_arrived, compute_done)](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/attention/mha_h100/mha_h100.cu), [kernels/gemm/educational_b200/README.md · Level 07](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_b200/README.md)
- Effect: claim: B200 GEMM 293 → 731 TFLOPs; source: kernels/gemm/educational_b200/README.md; conditions: 4096^3 BF16, Level 06→07
- Use in training: Structure custom training kernels as loader warp + compute warps + semaphore ring
- Pitfalls: a wrong phase bit ((idx/stages)%2) causes deadlock or races

```
warp::tma::load_async(k_smem[(kv_idx+1)%K::stages], g.k, kv_tile_idx, k_smem_arrived[(kv_idx+1)%K::stages]);
wait(compute_done[(kv_idx)%K::stages], (kv_idx/K::stages)%2);     // producer: wait for consumption
...
wait(k_smem_arrived[(kv_idx)%K::stages], (kv_idx/K::stages)%2);   // consumer: wait for arrival
warpgroup::mm_ABt(att_block, q_smem[warpgroupid], k_smem[(kv_idx)%K::stages]);
if(warpgroup::laneid() == 0) arrive(compute_done[(kv_idx)%K::stages], 1);
```

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- Evidence: [include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp · math_wg_order_barrier / WarpGroupRole](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp), [media/docs/cpp/efficient_gemm.md · Warp-Specialized Persistent Ping-Pong kernel design](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/efficient_gemm.md)
- Use in training: For large training GEMMs (H100+), compare ping-pong/cooperative kernels with the profiler to choose, and design custom fused kernels with dedicated load warps + compute warps
- Pitfalls: Cooperative splits one tile in half along M between two consumers -> large tiles, lower register pressure; ping-pong alternates per tile -> hides the epilogue. Choose by problem size
- Pitfalls: Passing the order barrier before the TMA store finishes lets the next consumer overwrite smem (must wait for store_tail)

```
// Order two Math WG's MMA one after the other, helps hide Epilogue
math_wg_order_barrier.wait();
collective_mainloop.mma(mainloop_pipeline, ..., accumulators, k_tile_count, ...);
math_wg_order_barrier.arrive();     // signal the next consumer WG to start MMA
collective_mainloop.mma_tail(...);
math_wg_order_barrier.wait();       // epilogues also in order -> while one does its epilogue, the other does MMA
```

### [jax-ml/jax-triton](../../analyses/jax-ml__jax-triton.md)

- Evidence: [https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py · emit_pipeline_warp_specialized (num_compute_wgs=2)](https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py)
- Use in training: Standard structure for large-batch policy/value net GEMM kernels
- Pitfalls: Creating accumulators on the memory-thread side wastes its registers and spills

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- Evidence: [lib/Dialect/TritonGPU/Transforms/WarpSpecialization/AutomaticWarpSpecialization.cpp · AutomaticWarpSpecialization](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/lib/Dialect/TritonGPU/Transforms/WarpSpecialization/AutomaticWarpSpecialization.cpp), [python/tutorials/06-fused-attention.py · tl.range(lo, hi, BLOCK_N, warp_specialize=warp_specialize)](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/06-fused-attention.py), [python/tutorials/gluon/08-warp-specialization.py · Gluon manual warp specialization](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/gluon/08-warp-specialization.py)
- Use in training: On Hopper/Blackwell, try turning on warp_specialize in Triton kernel loops and measure
- Pitfalls: On Blackwell the acc rescale must be split into two halves (split/join) to ease register pressure - see the tutorial branch

```
for start_n in tl.range(lo, hi, BLOCK_N, warp_specialize=warp_specialize):
```

