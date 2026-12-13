# Preload num_pipeline_stages-1 tiles with cp.async (commit/wait_group) (`multistage-async-copy-pipeline`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `latency-bound`, `memory-bandwidth`, `register-pressure`
- Repositories: 14

Also known as: 2-4 stage cp.async / 3-stage TMA pipeline / A multi-stage (stages) global->shared pipeline with cp.async, overlapped with a register double buffer / Async multi-stage global->shared copy with memcpy_async/cuda::pipeline without going through registers / Make the global->shared copy multi-stage asynchronous with the single line T.Pipelined(num_stages) (cp.async/TMA chosen automatically) / Multistage (4-stage) cp.async global→shared pipeline + shared→register double buffer / Pallas emit_pipeline — multi-buffered pipeline keeping max_concurrent_steps GMEM→SMEM async copies in flight (2 for occupancy, 4–6 for memory utilization) / Preload num_pipeline_stages-1 tiles with cp.async (commit/wait_group), A with an ldmatrix swizzle pattern, and handle stages after the last k with masks / Rewrite annotated loops into a software pipeline split into producer (load) and consumer (compute) stages (multi-versioned buffers indexed by floormod) / The compiler software pipeliner builds cp.async/TMA multi-stage buffers from num_stages / Turn contiguous, aligned global->shared vector transfers into nvgpu.device_async_copy (cp.async) groups for async copies (handles masked zero fill) / cp.async.cg (+L2 cache hint) multi-stage shared-memory pipeline, with shared-memory padding (SMEM_PAD_A/B) to avoid ldmatrix conflicts / cp.async.cg 16B global->smem async copy + K_STAGE (2-4) stage ring + commit/wait_group / cp.async/TMA multi-stage (K_PIPE_MAX) shared-memory pipeline with mbarrier-based producer-consumer synchronization / full/empty mbarrier ring (up to 16 stages); stages = (smem capacity - fixed)/per-stage size, minimum 3-4 stages enforced

## Cases

### [Bruce-Lee-LY/cuda_hgemm](../../analyses/Bruce-Lee-LY__cuda_hgemm.md)

- Evidence: [https://docs.nvidia.com/cuda/cuda-c-programming-guide/ · 4.13 Asynchronous Data Copies / 4.12 Pipelines](https://docs.nvidia.com/cuda/cuda-c-programming-guide/), [src/mma/mma_async_stage3.cu · mmaAsyncStage3Kernel (K_STAGE 3, CP_ASYNC_CG, CP_ASYNC_WAIT_GROUP)](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/mma/mma_async_stage3.cu), [src/common/ptx.h · CP_ASYNC_CG](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/common/ptx.h)
- Use in training: Overlap loading the next K tile with compute in large-batch policy GEMMs and observation encoders
- Pitfalls: .cg bypasses L1 (streaming), .ca caches in L1 - use .cg for GEMM tiles with no reuse
- Pitfalls: L2::128B prefetch hint is behind a CUDA 11.4+ macro branch

```
#define CP_ASYNC_CG(dst, src, Bytes) \
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(Bytes))
...
CP_ASYNC_COMMIT_GROUP();
smem_store_idx = (smem_store_idx + 1) % K_STAGE;
```

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- Evidence: [marlin/marlin_cuda_kernel.cu · Marlin (main loop, cp_async_wait<stages - 2>)](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu)
- Use in training: Base template for overlapping global reads with compute in hand-written training GEMM/fused kernels
- Pitfalls: both pipeline lengths must be even so the next iteration always starts at stage 0 and shared memory addresses resolve statically

```
const int STAGES = 4; // 4 pipeline stages fit into shared memory
for (int pipe = 0; pipe < stages;) {
  fetch_to_registers(k + 1, pipe % stages);
  fetch_to_shared((pipe + stages - 1) % stages, pipe, slice_iters >= stages);
```

### [NVIDIA/cuda-samples](../../analyses/NVIDIA__cuda-samples.md)

- Evidence: [cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu · MatrixMulAsyncCopyMultiStageLargeChunk](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu)
- Use in training: Hide load latency in Ampere+ GEMM and convolution

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- Evidence: [examples/cute/tutorial/sgemm_sm80.cu · gemm_device (cp_async_fence / cp_async_wait<K_PIPE_MAX-2>)](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/examples/cute/tutorial/sgemm_sm80.cu), [include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp · load / mma (producer_acquire, consumer_wait, consumer_release)](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp), [media/docs/cpp/pipeline.md · Async Pipeline](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/pipeline.md)
- Use in training: In GPU sim and training kernels, overlap large input streams with compute using multi-stage async copies
- Pitfalls: On sm80, more stages mean more shared memory -> fewer CTAs. Usually 3-5 stages
- Pitfalls: wgmma is asynchronous, so do not release the smem buffer before warpgroup_wait

```
pipeline.producer_acquire(smem_pipe_write);
copy(tma_load_a.with(*tma_barrier, mcast_mask_a), tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,write_stage));
...
pipeline.consumer_wait(smem_pipe_read, barrier_token);
warpgroup_arrive(); cute::gemm(tiled_mma, ...); warpgroup_commit_batch();
warpgroup_wait<K_PIPE_MMAS>();          // allow 1 wgmma in flight
pipeline.consumer_release(smem_pipe_release);
```

### [apache/tvm](../../analyses/apache__tvm.md)

- Evidence: [src/s_tir/transform/inject_software_pipeline.cc · PipelineRewriter / PipelineBodyRewriter](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/transform/inject_software_pipeline.cc), [src/s_tir/meta_schedule/schedule_rule/multi_level_tiling.cc · MultiLevelTilingObj::AddAsyncPipeline](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/meta_schedule/schedule_rule/multi_level_tiling.cc)
- Use in training: In hand-written kernels, prefetch K-loop loads ahead by the stage count and replicate buffers by the stage count
- Pitfalls: Skipped with empty stages on architectures without async copy

```
* \brief Rewriter for the body of the software pipeline. This pass inserts `floormod` to indices
* of the remapped tensor to select the version corresponding to the pipeline stage.
```

### [deepseek-ai/DeepGEMM](../../analyses/deepseek-ai__DeepGEMM.md)

- Evidence: [csrc/jit_kernels/heuristics/sm90.hpp · get_pipeline_config (smem_capacity = 232448, kNumMaxStages = 16)](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm90.hpp), [deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh · full_barriers / empty_barriers](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh)
- Use in training: Compute pipeline stage count from the smem budget and discard configs below the minimum stage count
- Pitfalls: empty barrier arrival count = multicast CTAs x math warps — getting it wrong deadlocks

```
const int num_stages = std::min((smem_capacity - smem_extra) / smem_per_stage, kNumMaxStages);
// To hide TMA latency, the stage count should be at least 3; for small matrices, at least 4
if (num_stages < 3 or (block_m * block_n < 128 * 192 and num_stages < 4)) continue;
```

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- Evidence: [02_matmul_sm80/matmul_v6.cu · load_AB (stage_id = k_iter % NUM_STAGES)](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm80/matmul_v6.cu), [07_attention/README.md · v4 (cp.async 4-stage) / v6 (TMA 3-stage)](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/07_attention/README.md)
- Effect: claim: Attention v1 68.2% → v3 (2-stage) 90.6% → v6 (TMA 3-stage) 96.96% SOL; source: 07_attention/README.md; conditions: RTX 5090 400W
- Use in training: Hide HBM loads behind compute in attention/GEMM-based policy networks
- Pitfalls: 4 stages can be slower than 3 (5090 600W v4 vs v5) — pick stage count by measurement

### [jax-ml/jax-triton](../../analyses/jax-ml__jax-triton.md)

- Evidence: [https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md · plgpu.emit_pipeline (max_concurrent_steps)](https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md)
- Use in training: Measure both 2 and 4–6 stages in JAX custom kernels
- Pitfalls: SMEM grows with stage count — autotuning recommended

```
Low values (e.g. 2) can sometimes achieve higher occupancy (due to lower SMEM usage) which can improve
throughput in ALU-heavy kernels ... Larger values (between 4 and 6) will work best for kernels that
can't take advantage of extra occupancy
```

### [llvm/llvm-project](../../analyses/llvm__llvm-project.md)

- Evidence: [mlir/lib/Dialect/NVGPU/Transforms/CreateAsyncGroups.cpp · createAsyncGroups](https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/NVGPU/Transforms/CreateAsyncGroups.cpp)
- Use in training: cp.async bypasses registers, lowering register pressure during loads and overlapping with compute
- Pitfalls: Non-contiguous or masked writes cannot be converted — they remain register-staged copies

```
/// Return "true" if the given vector transfer op is contiguous and suitable
/// for replacement with an async copy.
/// ... A vector.mask with a passthru is not
/// supported, since the async copy zero-fills the elements that it does not read.
```

### [mit-han-lab/omniserve](../../analyses/mit-han-lab__omniserve.md)

- Evidence: [kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu · cp_async_cg_A / global_to_share_one_stage_A](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu)
- Use in training: A pipeline of the same family as Marlin

```
"  @p cp.async.cg.shared.global" L2_CACHEHINT(128) " [%1], [%2], %3;"
```

### [modular/modular](../../analyses/modular__modular.md)

- Evidence: [max/kernels/src/linalg/matmul/gpu/_multistage_gemm_gpu.mojo · multistage_mma (prefetch_init, async_copy_commit_group, async_copy_wait_group, make_ldmatrix_swizzle)](https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/gpu/_multistage_gemm_gpu.mojo)
- Use in training: The basic pipeline form for direct GEMM on Ampere-class GPUs
- Pitfalls: B swizzle is unsupported for FP8 + transpose_b=False (TODO KERN-1337)

```
# Prefetch (num_pipeline_stages - 1) stages. A stage past the last k tile
comptime for stage in range(num_pipeline_stages - 1):
    if stage < prefetch_iters:
comptime swizzle_a_pattern = make_ldmatrix_swizzle[...]
```

### [tile-ai/tilelang](../../analyses/tile-ai__tilelang.md)

- Evidence: [examples/gemm/example_gemm.py · T.Pipelined](https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/gemm/example_gemm.py)
- Use in training: Writing training kernels in the DSL leaves pipelining and swizzling to the compiler
- Pitfalls: Stage count trades off against shared-memory capacity and occupancy - chosen by auto-tuning

```
for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
    T.copy(A[by * block_M, k * block_K], A_shared)
    T.copy(B[k * block_K, bx * block_N], B_shared)
    T.gemm(A_shared, B_shared, C_local)
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- Evidence: [lib/Dialect/TritonGPU/Transforms/Pipeliner/SoftwarePipeliner.cpp · SoftwarePipeliner](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/lib/Dialect/TritonGPU/Transforms/Pipeliner/SoftwarePipeliner.cpp), [lib/Dialect/TritonGPU/Transforms/Pipeliner/WGMMAPipeline.cpp · WGMMA pipeline](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/lib/Dialect/TritonGPU/Transforms/Pipeliner/WGMMAPipeline.cpp)
- Use in training: Put num_stages on the tuning axis of Triton kernels and leave memory-latency hiding to the compiler
- Pitfalls: Raising the stage count increases shared memory and reduces concurrent blocks - search with the tuner

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- Evidence: [csrc/quantization/marlin/marlin_template.h · Marlin (wait_for_stage, fetch_to_shared, start_pipes)](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/marlin_template.h)
- Use in training: Memory-bound kernels hide the next tile's load behind the current tile's compute
- Pitfalls: Because of the register double buffer only stages-2 loads are in flight at once
- Pitfalls: The pipeline length must be even so the next iteration starts at index 0 and all shared-memory addresses become static

```
// We only have `stages - 2` active fetches since we are double buffering
cp_async_wait<stages - 2>();
__syncthreads();
...
if (k == b_sh_wr_iters - 2) {
  fetch_to_shared((pipe + stages - 1) % stages, pipe, slice_iters >= stages);
  pipe++; wait_for_stage();
}
matmul(k, pipe - (k >= b_sh_wr_iters - 2 ? 1 : 0));
```

