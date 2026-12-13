# Grid-stride loop sums several elements per thread in registers first (reduce6), then intra-warp __shfl_down_sync (`warp-shuffle-reduction`)

- Category: `thread-sync-reduction`
- Bottleneck: `host-sync`, `instruction-throughput`, `latency-bound`, `low-occupancy`, `memory-bandwidth`, `memory-roundtrip`, `uncoalesced-access`
- Repositories: 8

Also known as: A block cooperatively reads one row (coalesced) then smem tree reduction -> warp shuffle reduction / GEMV reduction via rfactor into per-thread partial sums -> warp shuffle (shared-memory allreduce if unavailable) / Grid-stride loop adds several elements per thread in registers first (reduce6) and uses __shfl_down_sync inside the warp - fewer shared-memory accesses and __syncthreads / Normalize by max load with a single-warp __shfl_xor_sync butterfly reduction / Reduce row max/sum within registers via a 4-thread (quad) __shfl_xor butterfly / Two-stage block reduction - __shfl_xor_sync warp reduce -> 32-slot shared memory -> warp reduce again / Warp reduction - the redux.sync hardware instruction for supported ops, otherwise a shfl.down butterfly / Warp-shuffle (__shfl_down_sync) reduction + 128-bit vector loads up to the HBM bandwidth limit

## Cases

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- Evidence: [hopper/softmax.h · quad_allreduce_](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/softmax.h)
- Use in training: Row-wise statistics (normalization, log-probs) via shuffles without shared memory
- Pitfalls: Given the MMA accumulator layout, one row spans 4 threads - if the layout changes, the reduction width changes

### [Maharshi-Pandya/cudacodes](../../analyses/Maharshi-Pandya__cudacodes.md)

- Evidence: [softmax/kernels/sharedmem_2.cu · smem reduction](https://github.com/Maharshi-Pandya/cudacodes/blob/9a459b1007c68430c801389f4eaf31cf31b906a6/softmax/kernels/sharedmem_2.cu), [softmax/kernels/shfl_3.cu · __shfl_down_sync](https://github.com/Maharshi-Pandya/cudacodes/blob/9a459b1007c68430c801389f4eaf31cf31b906a6/softmax/kernels/shfl_3.cu)
- Effect: claim: 88.1ms -> 6.61ms (smem reduction stage); source: softmax/README.md; conditions: GTX 1050Ti
- Use in training: Assign one block per row in batch x action-dimension softmax
- Pitfalls: Naive with one thread owning an entire row has neither coalescing nor parallelism - the biggest gain is splitting the row across a block

### [NVIDIA/cccl](../../analyses/NVIDIA__cccl.md)

- Evidence: [cub/cub/warp/specializations/warp_reduce_shfl.cuh · WarpReduceShfl (warp_redux branch)](https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/warp/specializations/warp_reduce_shfl.cuh)
- Use in training: Integer counts (number of finished entities, mask sums) in a single redux.sync instruction
- Pitfalls: redux.sync supports only integer types and some ops (SM80+)

```
if constexpr (is_full_warp && (AllValidLanes || has_identity) && is_warp_redux_op_supported<ReductionOp, T>)
  if (const auto output = _CUB::detail::warp_redux(reduce_value, member_mask, reduction_op)) ...
```

### [NVIDIA/cuda-samples](../../analyses/NVIDIA__cuda-samples.md)

- Evidence: [cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu · reduce6 / reduce7](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu)
- Use in training: Basic form of loss, norm and statistics reduction kernels
- Pitfalls: Template branches such as nIsPow2 remove bounds checks at compile time to be fast

```
while (i < n) {
    mySum += g_idata[i];
    if (nIsPow2 || i + blockSize < n) mySum += g_idata[i + blockSize];
    i += gridSize;
}
...
mySum += __shfl_down_sync(mask, mySum, offset);
```

### [apache/tvm](../../analyses/apache__tvm.md)

- Evidence: [python/tvm/s_tir/dlight/gpu/gemv.py · GEMV.apply](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/dlight/gpu/gemv.py)
- Use in training: Reductions like batch-1 inference (matrix-vector) and value heads use per-thread partial sums + warp shuffle

### [deepseek-ai/LPLB](../../analyses/deepseek-ai__LPLB.md)

- Evidence: [lplb/resources/csrc-tmpl/minilp.cu · kernel_solve (Scale global_workload to have max value of 1)](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/resources/csrc-tmpl/minilp.cu)
- Use in training: For max/sum of small vectors use one warp instead of a block reduction.

```
for (int offset = 16; offset > 0; offset >>= 1)
  workload_max = fmaxf(workload_max, __shfl_xor_sync(0xffffffff, workload_max, offset));
```

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- Evidence: [llmc/cuda_utils.cuh · warpReduceSum / warpReduceMax / blockReduce](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/cuda_utils.cuh)
- Use in training: Basic building block for row reductions in LayerNorm, softmax, and norm computation.
- Pitfalls: Static 128B shared memory per call — use final_sync=true inside loops.

```
for (int offset = 16; offset > 0; offset /= 2)
    val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
...
if (lane_id == 0) { shared_val[warp_id] = warp_val; }
__syncthreads();
warp_val = (lane_id < num_warps) ? shared_val[lane_id] : out_of_bounds;
```

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- Evidence: [h100/sum.cu · warpReduce2 / sumKernel2](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/sum.cu)
- Effect: claim: 3240 GB/s (cub 3193 GB/s); source: h100/sum.cu; conditions: H100, 2^30 int
- Use in training: Finish reductions such as reward sums, return normalization and log-probability sums without a shared-memory round trip
- Pitfalls: The final atomicAdd sum is nondeterministic for float

```
for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
    sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
```

