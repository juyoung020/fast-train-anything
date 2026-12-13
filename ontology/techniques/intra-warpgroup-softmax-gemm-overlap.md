# Two-stage pipeline within a warpgroup: issue iteration n's QK^T GEMM and n+1's PV GEMM asynchronously, softmax in between (`intra-warpgroup-softmax-gemm-overlap`)

- Category: `async-pipelining`
- Bottleneck: `latency-bound`, `register-pressure`, `tensor-core-underuse`
- Repositories: 1

Also known as: Two-stage pipeline within a warpgroup - issue iteration n's QK^T GEMM and n+1's PV GEMM asynchronously, with softmax in between

## Cases

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- Evidence: [hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp · mma (fwd_step, IntraWGOverlap, RescaleOBeforeGemm)](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp)
- Use in training: For kernels with elementwise ops between two GEMMs (attention, MLP+activation), issue the next iteration's GEMM early to overlap
- Pitfalls: S and O accumulators and P are live simultaneously, causing register pressure - for headdim>128 the O rescale moves before the GEMM (RescaleOBeforeGemm)

```
// Each step does gemm0 for iter n_block, gemm1 for iter n_block + 1, and softmax for iter n_block.
flash::gemm</*zero_init=*/true, /*wg_wait=*/-1>(tiled_mma_qk, tSrQ, tSrK(...), tSrS);
flash::gemm</*zero_init=*/false, /*wg_wait=*/-1>(tiled_mma_pv, tOrP, tOrV(...), tOrO);
warp_scheduler_barrier_arrive();
warpgroup_wait<1>();                      // start softmax once QK is done; PV keeps running
pipeline_k.consumer_release(smem_pipe_read);
... online_softmax(tSrS) ...
```

