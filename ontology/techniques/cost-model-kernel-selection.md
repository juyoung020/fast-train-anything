# estimate_cycles = MAC/kernel_macs_cycle + packing bytes/prepare_bytes_cycle + merge bytes/merge_byte… (`cost-model-kernel-selection`)

- Category: `autotuning`
- Bottleneck: `instruction-throughput`, `load-imbalance`
- Repositories: 1

Also known as: estimate_cycles = MAC/kernel_macs_cycle + packing bytes/prepare_bytes_cycle + merge bytes/merge_bytes_cycle, proportional penalty when parallelism is below thread count - pick the lowest-cost candidate kernel

## Cases

### [ARM-software/ComputeLibrary](../../analyses/ARM-software__ComputeLibrary.md)

- Evidence: [src/core/NEON/kernels/arm_gemm/gemm_interleaved.hpp · GemmInterleaved::estimate_cycles](https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/gemm_interleaved.hpp), [src/core/NEON/kernels/arm_gemm/gemm_fp32.cpp · GemmImplementation candidate list (is_supported / cycle_estimate / instantiate lambdas)](https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/gemm_fp32.cpp)
- Use in training: Cost model that picks a GEMM path instantly from policy-net shape (batch, hidden) without measurement - default before measured autotuning
- Pitfalls: New cores not in the table use defaults -> selection may be wrong

```
float mac_cycles     = static_cast<float>(total_macs) / params.kernel_macs_cycle;
float prepare_cycles = static_cast<float>(prepare_bytes) / params.prepare_bytes_cycle;
float merge_cycles   = static_cast<float>(merge_bytes) / params.merge_bytes_cycle;
float parallelism_available = static_cast<float>(iceildiv(args._Msize, strategy::out_height()) * args._nbatches) * 0.9f;
if (parallelism_available < args._maxthreads) {
    total_cycles *= (static_cast<float>(args._maxthreads) / parallelism_available);
```

