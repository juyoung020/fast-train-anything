# Sort MoE tokens per expert via histogram + warp scan, pad to block size (single CTA, ranks kept in registers) (`moe-token-align-sort`)

- Category: `kernel-structure`
- Bottleneck: `launch-overhead`, `load-imbalance`
- Repositories: 1

Also known as: Sort MoE tokens per expert with a histogram and warp scan and pad to the block size (single CTA, ranks held in registers)

## Cases

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- Evidence: [python/sglang/kernels/jit/csrc/moe/moe_align_kernel.cu · moe_align_single_cta_kernel](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/moe/moe_align_kernel.cu)
- Use in training: Finish the stage before per-expert grouped GEMM in MoE policy and value-network training and inference in one kernel
- Pitfalls: If the token count exceeds the block thread count, the multi-CTA path must be used

```
// One lane per assignment and one per bucket (including -1). Keep each
// assignment's histogram rank in a register until its bucket offset is known.
rank = atomicAdd(&buckets[bucket], 1);
...
const int inclusive = device::warp::inclusive_sum(blocks, lane, mask);
```

