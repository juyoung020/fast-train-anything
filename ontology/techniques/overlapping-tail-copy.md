# Handle tail bytes with two overlapping wide loads/stores from front and back (no byte loop) (`overlapping-tail-copy`)

- Category: `simd-intrinsics`
- Bottleneck: `branch-divergence`, `instruction-throughput`
- Repositories: 1

Also known as: Handle tail bytes with two overlapping wide loads and stores from the front and back (removing the byte loop)

## Cases

### [openucx/ucx](../../analyses/openucx__ucx.md)

- Evidence: [src/ucs/arch/x86_64/cpu_nt_avx2.inl · ucs_x86_avx2_nt_tail_copy](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucs/arch/x86_64/cpu_nt_avx2.inl)
- Use in training: Handle leftover elements of a SIMD kernel by overlapping the last vector instead of a scalar loop
- Pitfalls: Being overlapping stores, it must not be used in memmove situations where dst and src overlap

```
if (len >= 32) {
    y0 = _mm256_loadu_si256(src);
    y1 = _mm256_loadu_si256(UCS_PTR_BYTE_OFFSET(src, len - 32));
    _mm256_store_si256(dst, y0);
    _mm256_storeu_si256((__m256i *)UCS_PTR_BYTE_OFFSET(dst, len - 32), y1);
```

