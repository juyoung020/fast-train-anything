# Keep one WGMMA always in flight with delay_release=1 + wgmma_wait(1) so the tensor-core pipeline never drains (`wgmma-async-warpgroup-mma`)

- Category: `tensor-cores`
- Bottleneck: `latency-bound`, `register-pressure`, `tensor-core-underuse`
- Repositories: 3

Also known as: Hopper wgmma - a 128-thread warpgroup issues async MMA through smem descriptors, overlapped with commit/wait / delay_release=1 + wgmma_wait(1) keeps one WGMMA always in flight so the tensor core pipeline never drains / wgmma.mma_async (m64nNk16) + shared-memory descriptor (128B swizzle) asynchronous tensor core

## Cases

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- Evidence: [include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp · mma (warpgroup_arrive / warpgroup_commit_batch / warpgroup_wait)](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp), [examples/cute/tutorial/hopper/wgmma_tma_sm90.cu · wgmma example](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu)
- Use in training: H100 training kernels need wgmma to approach tensor-core rated throughput, mma.sync is about half (inferred)
- Pitfalls: Choose the SS (both in smem) or RS (A in registers) variant - RS is better when A is converted (mixed precision)

```
warpgroup_arrive();
cute::gemm(tiled_mma, tCrA(_,_,_,read_stage), tCrB(_,_,_,read_stage), accum);
warpgroup_commit_batch();
warpgroup_wait<K_PIPE_MMAS>();
```

### [jax-ml/jax-triton](../../analyses/jax-ml__jax-triton.md)

- Evidence: [https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py · matmul_kernel.mma_body](https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py), [https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md · delay_release](https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md)
- Use in training: When hand-writing Hopper GEMMs, keep one MMA in flight + delay buffer release by one stage
- Pitfalls: Not waiting on wgmma without delay_release overwrites buffers the pipeline is still reading — silent data race

```
def mma_body(idxs, a_smem, b_smem, acc_ref):
  plgpu.wgmma(acc_ref, a_smem.at[wg_m_slice], b_smem.at[:, wg_n_slice])
  plgpu.wgmma_wait(delay_release)
  return acc_ref
```

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- Evidence: [h100/matmul/matmul_12.cuh · make_smem_desc / wgmma256 / warpgroup_arrive / warpgroup_commit_batch](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_12.cuh)
- Use in training: The basic unit that raises the ceiling of BF16 policy and value-network training GEMM on Hopper to cuBLAS level
- Pitfalls: Only the first k iteration has ScaleD=0 (accumulator init), then 1 - branch removed via a template argument
- Pitfalls: The TMA tensor-map swizzle (CU_TENSOR_MAP_SWIZZLE_128B) and the descriptor swizzle bits must match

```
desc |= matrix_descriptor_encode((uint64_t)16) << 16;
desc |= matrix_descriptor_encode((uint64_t)1024) << 32;
desc |= 1llu << 62; // 128B swizzle
"wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 ..."
```

