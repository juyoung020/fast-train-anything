# FA4: skip O rescaling when the row max rises less than a threshold (log2 units) (rescale_threshold) (`conditional-softmax-rescale`)

- Category: `divergence`
- Bottleneck: `instruction-throughput`
- Repositories: 1

Also known as: FA4 - skip O rescale when the row max rises less than a threshold (in log2 units) (rescale_threshold)

## Cases

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- Evidence: [flash_attn/cute/softmax.py · update_row_max (rescale_threshold)](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/flash_attn/cute/softmax.py), [flash_attn/cute/flash_fwd_sm100.py · Note [Low Precision Scaling]](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/flash_attn/cute/flash_fwd_sm100.py)
- Use in training: In streaming kernels with cumulative normalization, reduce normalizer updates with a threshold
- Pitfalls: With a lagged max, P can grow up to 2^(max_offset+threshold), so watch for saturating low-precision (FP8) max values (#2716 comment)

```
if cutlass.const_expr(self.rescale_threshold > 0.0):
    if acc_scale_ >= -self.rescale_threshold:   # if max change is small, keep previous max and skip rescale
```

