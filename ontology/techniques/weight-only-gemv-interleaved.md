# W4A16 GEMV: store 4 output rows interleaved so threads read float4 (32 int4) and dequantize in registers (`weight-only-gemv-interleaved`)

- Category: `kernel-structure`
- Bottleneck: `latency-bound`, `memory-bandwidth`
- Repositories: 1

Also known as: W4A16 GEMV - store 4 output rows interleaved so a thread reads them as float4 (32 int4), dequantizes in registers, and reduces only the interleaved partial sums with shfl_xor 16, 8, 1

## Cases

### [mit-han-lab/llm-awq](../../analyses/mit-han-lab__llm-awq.md)

- Evidence: [awq/kernels/csrc/quantization_new/gemv/gemv_cuda.cu · gemv_kernel, warp_reduce](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/kernels/csrc/quantization_new/gemv/gemv_cuda.cu)
- Use in training: For batch 1-4 low-bit policy inference, use a 128-bit-load GEMV + partial-warp shuffle reduction instead of GEMM
- Pitfalls: The interleaved storage format is tied to the kernel and needs weight repacking (offline-weight-repack)
- Pitfalls: Structure taken from TRT-LLM weightOnlyBatchedGemv (file header comment)

```
// use float4 to load weights, each thread load 32 int4 numbers (1 x float4, 128 bit)
*((float4*)(local_qweights)) = *((float4*)(blk_weight_ptr + (idx * kInterleave * IC + kk)/ PACK_FACTOR));
// T0 + T1 + T8 + T9 + T16 + T17 + T24 + T25 (kInterleave = 4)
fpsum[i] += __shfl_xor_sync(~0, fpsum[i], 16);
fpsum[i] += __shfl_xor_sync(~0, fpsum[i], 8);
fpsum[i] += __shfl_xor_sync(~0, fpsum[i], 1);
```

