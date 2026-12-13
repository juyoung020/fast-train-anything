# Subtract sequence mean from K to remove channel-bias outliers before INT8 quantization; softmax row-shift invariance keeps results, only LSE corrected (`smooth-k-int8-attention`)

- Category: `quantization`
- Bottleneck: `numerical-drift`, `tensor-core-underuse`
- Repositories: 1

Also known as: Subtract the sequence mean from K to remove outliers (channel bias) before INT8 quantization - results are identical by softmax's row-shift invariance, with only the LSE corrected

## Cases

### [thu-ml/SageAttention](../../analyses/thu-ml__SageAttention.md)

- Evidence: [sageattention/core.py · sageattn_qk_int8_pv_fp16_triton (smooth_k, km = k.mean)](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py)
- Use in training: Before low-precision matmul, shrink dynamic range with a result-preserving shift (mean subtraction) to reduce quantization error
- Pitfalls: The mean computation has slight overhead (docs) - it pays off only when fused into the quantization kernel

```
if smooth_k:
    km = k.mean(dim=seq_dim, keepdim=True)
...
return o, lse / 1.44269504 + lse_correction * sm_scale if smooth_k else lse / 1.44269504
```

