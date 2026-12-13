# Triton TensorDescriptor (TMA) load/store + warp_specialize K loop + config pre-pruning (`warp-specialized-producer-consumer`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `latency-bound`, `memory-bandwidth`, `tensor-core-underuse`
- Repositories: 5

Also known as: Separate producer warps (TMA loads) and MMA-issue warps + a multi-stage pipeline with per-stage mbarrier parity (sm90/sm100) / Split warpgroups by role - TMA load warp + QK GMMA/softmax warpgroup + PV GMMA warpgroup / TMA async loads + an mbarrier full/empty ring buffer + producer/consumer warpgroup separation / tcgen05 Blackwell matmul — step by step from pipelining → warp specialization → 2-SM MMA → persistent kernel

## Cases

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- Evidence: [emerging_optimizers/triton_kernels/syrk.py · matmul_tma_set_block_size_hook](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/triton_kernels/syrk.py), [emerging_optimizers/triton_kernels/syrk.py · prune_invalid_configs](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/triton_kernels/syrk.py)
- Use in training: Lets Triton kernels on Hopper and later use TMA async copies and producer/consumer warp separation to hide memory latency.
- Pitfalls: The descriptor block_shape must be set to the tile size in the autotune pre_hook
- Pitfalls: Compiler hints like tl.assume(pid_m >= 0) simplify index computation

```
for tm in (64, 128, 256) for tn in (64, 128, 256) for tk in (64, 128, 256)
for gm in (2, 4, 8) for nw in (4, 8) for ns in (2, 3, 4)
nargs["a_desc"].block_shape = [TILE_K, TILE_M] if TRANS else [TILE_M, TILE_K]
```

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- Evidence: [cpp/kernels/xqa/mha_sm90.cu · kernel_mha (warpIdx.z == 0 / 1 / 2)](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/mha_sm90.cu)
- Use in training: On sm90 and later, split memory-bound kernels into dedicated load warps and compute warps to overlap TMA waits with compute
- Pitfalls: Stages must be handed off with shared-memory barriers (producer-consumer), and register budgets must differ per role to preserve occupancy

```
__launch_bounds__(128 * 3, headElems* ctaNbQHeads <= 128 * 16 ? 3 : 2)
auto const warpIdx = getWarpIdx(uint3{128, 1, 3});
if (warpIdx.z == 0) { ... gmma::mma_async_shmA ... }
else if (warpIdx.z == 1) { ... }
else { assert(warpIdx.z == 2); /* Q/K/V loader warps */ }
```

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- Evidence: [02_matmul_sm100/README.md · v3 pipelining 914 / v4 warp specialization 1053 / v5 2-SM MMA 1169 / v6 persistent 1273](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm100/README.md), [02_matmul_sm100/matmul_v4.cu · warp-specialized kernel](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm100/matmul_v4.cu)
- Effect: claim: v2b 721 → v7c 1326 TFLOPS; source: 02_matmul_sm100/README.md; conditions: B200 BF16 4096^3
- Use in training: Map of what each step gains when hand-writing training GEMMs on Blackwell
- Pitfalls: TMA 16B swizzle → 128B swizzle alone gives 255 → 699 TFLOPS (v1→v2) — swizzle width is the largest single factor
- Pitfalls: mbarrier/tmem errors show up as launch failures rather than runtime errors

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- Evidence: [h100/matmul/matmul_12.cuh · matmulKernel12 (wg_idx==0 producer, expect_bytes, wait(&empty[qidx], p))](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_12.cuh)
- Use in training: When hand-writing large policy-network GEMM and attention kernels, have different warpgroups handle loads and tensor-core compute to hide HBM latency
- Pitfalls: Tiles wider than 64 columns cannot use 2D TMA and must be split into a 3D tensor map (64, row, col/64) (code comment - undocumented)
- Pitfalls: Deadlock unless the phase bit p is flipped each time the ring wraps around
- Pitfalls: Only one thread (tid==0) of the producer issues TMA and the rest are left idle

```
if (qidx == QSIZE) { qidx = 0; p ^= 1;}
wait(&empty[qidx], p);
expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16));
load_async(&sA[qidx*BK*BM], &tensorMapA, &full[qidx], block_k_iter*BK, num_block_m*BM);
```

### [verl-project/verl](../../analyses/verl-project__verl.md)

- Evidence: [verl/workers/kernel/linear_cross_entropy/tilelang/lce_cuda.py · linear_cross_entropy_fwd_mainloop_sm100](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/workers/kernel/linear_cross_entropy/tilelang/lce_cuda.py)
- Use in training: Run the hidden x vocabulary projection and online logsumexp in one kernel without tensor-core waits
- Pitfalls: With several vocabulary tiles the stage count is limited to 2 (effective_num_stages) - because of waiting for TMEM accumulator reuse
- Pitfalls: In a 2-CTA cluster the weight tile is loaded split by BLOCK_N/2

```
if tx < 32:
    T.mbarrier_wait_parity(consumed[stage], parity ^ 1)
    T.tma_copy(hidden[...], hidden_shared[stage, :, :], barrier=loaded[stage])
elif cta_id == 0 and tx < 64:
    T.mbarrier_wait_parity(loaded[stage], parity)
    T.tcgen05_gemm(hidden_shared[stage], weight_shared[stage], logits_tmem,
                   transpose_B=True, mbar=consumed[stage], clear_accum=k_tile == 0, use_2cta=True)
```

