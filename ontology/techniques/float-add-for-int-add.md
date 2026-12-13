# Replace integer adds with 0<=x,y<=2^22 by denormal float adds (__uint_as_float) to avoid integer-pipe contention with compares and bit ops (`float-add-for-int-add`)

- Category: `simd-intrinsics`
- Bottleneck: `instruction-throughput`
- Repositories: 1

Also known as: Replace 0<=x,y<=2^22 integer adds with denormal float adds (__uint_as_float) to avoid integer-pipe contention with compare/bit ops

## Cases

### [deepseek-ai/DeepSelect](../../analyses/deepseek-ai__DeepSelect.md)

- Evidence: [csrc/cuda_kernels/common_parts.cuh · unit_base_f = __uint_as_float(...); index0 = __float_as_uint(unit_base_f + __uint_as_float(i % 4 * 2))](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh), [docs/DeepSelect-deep-dive.md · Implementation](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/docs/DeepSelect-deep-dive.md)
- Use in training: In kernels saturating integer/bit ops, move index adds to the FP pipe.
- Pitfalls: With FTZ/DAZ (--use_fast_math) denormals flush to 0 and results are wrong.

```
uint32_t index0 = __float_as_uint(unit_base_f + __uint_as_float(i % 4 * 2));
```

