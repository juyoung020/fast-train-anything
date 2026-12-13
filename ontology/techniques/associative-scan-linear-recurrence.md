# Linear recurrence as a block-parallel scan over the associative op (a,b)∘(a',b') = (a'a, a'b + b') (cub::BlockScan WARP_SCANS) (`associative-scan-linear-recurrence`)

- Category: `algo-selection`
- Bottleneck: `iteration-count`, `latency-bound`
- Repositories: 1

Also known as: Turn the linear recurrence into a block-parallel scan of the combine operation (a,b)∘(a',b') = (a'a, a'b + b') (cub::BlockScan WARP_SCANS)

## Cases

### [state-spaces/mamba](../../analyses/state-spaces__mamba.md)

- Evidence: [csrc/selective_scan/selective_scan_common.h · SSMScanOp<float>](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan_common.h), [csrc/selective_scan/selective_scan_fwd_kernel.cuh · selective_scan_fwd_kernel (BlockScanT ... InclusiveScan)](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan_fwd_kernel.cuh)
- Use in training: Turn time-axis recurrences such as GAE, discounted returns and linear-dynamics rollouts into a parallel scan instead of a sequential loop (depth log T for time length T)
- Pitfalls: The combine order changes so results are not bit-identical to sequential computation - compare with a tolerance
- Pitfalls: If very small or large a products accumulate, underflow/overflow - handle in the exp exponent domain

```
__device__ float2 operator()(const float2 &ab0, const float2 &ab1) const {
    return make_float2(ab1.x * ab0.x, ab1.x * ab0.y + ab1.y);
}
thread_data[i] = make_float2(exp2f(delta_vals[r][i] * A_val[r]), B_val * delta * u);   // a = exp(ΔA), b = ΔBu
```

