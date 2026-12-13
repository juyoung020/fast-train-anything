# K-axis splitting (split-K/sliced-K) and Stream-K (distribute K iterations evenly across SMs ignoring tile boundaries, then fixup reduction) (`split-k-stream-k`)

- Category: `kernel-structure`
- Bottleneck: `load-imbalance`, `low-occupancy`, `tail-latency`
- Repositories: 6

Also known as: Decide split_k automatically from the SM count / grid size (avoid for small K) / Give each SM a similar-size 'stripe' of tiles crossing column slices along k to maximize SM utilization and minimize global reduction / MMQ stream-k decomposition + fixup buffer to reconcile partial sums / Split along K (split-K/sliced-K) and Stream-K (ignore tile boundaries, distribute K iterations evenly over SMs, then fixup reduction) / Split output columns into stripes to fit the SM count and sequentially reduce only where the k axis splits via a global lock (stream-K style) / When M and N are small and K is long, split K into 2-32 pieces, run in parallel and sum (axpby)

## Cases

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- Evidence: [marlin/marlin_cuda_kernel.cu · Marlin (init_slice, barrier_acquire/barrier_release)](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu)
- Use in training: Remove tail loss from real models' small or awkward matrix sizes not divisible by SM count
- Pitfalls: global reduction is serialized with a lock array + ld.global.acquire / red.relaxed, so a zero-initialized workspace must be passed
- Pitfalls: partial sums are written as FP16, so precision loss possible for very large k (inferred)

```
// Each threadblock processes one "stripe" of the B matrix with (roughly) the same size, which might involve multiple
// column "slices" ...   0 1 3 / 0 2 3 / 1 2 4
// we perform this reduction serially in L2 cache ... we write out results in FP16 (but still reduce with FP32 compute).
```

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- Evidence: [include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp · PersistentTileSchedulerSm90StreamK (fixup, separate reduction)](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp), [media/docs/cpp/efficient_gemm.md · Parallelized Reductions](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/efficient_gemm.md)
- Use in training: Fills the SMs in GEMMs with small M,N and large K (small-batch policy updates, weight gradients)
- Pitfalls: Needs partial-sum workspace memory, and fixup reduction order can be non-deterministic

```
// Persistent Thread Block (TB) scheduler leveraging stream-K decomposition
// If [splits] > 1, stream-K decomposition logic is bypassed in favor of a split-K decomposition.
// Fixup is not needed for invalid or data-parallel tiles
```

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- Evidence: [ggml/src/ggml-cuda/mmq.cuh · mul_mat_q_process_tile (fixup, tmp_fixup)](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/mmq.cuh)
- Use in training: When tile count does not match SM count, split along k to fill the SMs
- Pitfalls: The fused gate/up path does not split K (static_assert)

### [ml-explore/mlx](../../analyses/ml-explore__mlx.md)

- Evidence: [mlx/backend/metal/matmul.cpp · steel_gemm_splitk_axpby](https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/backend/metal/matmul.cpp)
- Use in training: Fill the GPU with split-K in small-batch value-network backprop (weight gradient = long K)
- Pitfalls: A partial-sum buffer (M*N*partitions) and a summation kernel are added

```
// As _tk grows use more partitions, as _tm * _tn grow use fewer partitions
int split_k_partitions =
    std::min(std::max(2, next_power_of_2(_tk / (_tm * _tn))), 32);
int gemm_k_iterations = (K / bk) / split_k_partitions;
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- Evidence: [python/triton_kernels/triton_kernels/matmul_details/opt_flags_details/opt_flags_nvidia.py · compute_split_k](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton_kernels/triton_kernels/matmul_details/opt_flags_details/opt_flags_nvidia.py)
- Use in training: For small-batch GEMMs, split K only when the grid is smaller than the SMs

```
split_k = n_sms // grid_size
# avoid split_k for small k
split_k = min(split_k, num_block_k // 4)
split_k = max(split_k, 1)
```

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- Evidence: [csrc/quantization/marlin/marlin_template.h · Marlin (barrier_acquire, global_reduce_fp32)](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/marlin_template.h)
- Use in training: GEMMs with small M and large N and K such as batch-1 decode have fewer tiles than SMs, so split k to fill the SMs
- Pitfalls: Cross-block reduction must guarantee ordering with fence.acq_rel.gpu + a lock counter
- Pitfalls: An fp16 global reduction loses precision - the use_fp32_reduce option is provided

```
// Each threadblock processes one "stripe" of the B matrix with (roughly) the
// same size, which might involve multiple column "slices" ...
//   0 1 3
//   0 2 3
//   1 2 4
```

