# Convert and permute 16x8 MMA fp32 accumulator fragments to half in registers and feed them as the A operand of the next 16x16 MMA (no shared-memory round trip) (`accumulator-as-next-mma-operand`)

- Category: `tensor-cores`
- Bottleneck: `memory-roundtrip`, `register-pressure`
- Repositories: 1

Also known as: Convert the fp32 accumulator fragment of a 16x8 MMA to half and rearrange it in registers to use directly as the A operand of the next 16x16 MMA (no shared-memory round trip, back-to-back GEMM)

## Cases

### [modular/modular](../../analyses/modular__modular.md)

- Evidence: [max/kernels/src/linalg/matmul/gpu/_multistage_gemm_gpu.mojo · _pack_c_frags_as_a_frags](https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/gpu/_multistage_gemm_gpu.mojo)
- Use in training: When writing a 2-layer MLP (Linear -> activation -> Linear) as one kernel, feed the first GEMM result from registers into the second GEMM
- Pitfalls: The fp32->half downcast loses precision - suited to cases whose range is normalized, like attention P·V

```
"""Packs the `(2 * num_m_mmas, c_frag_size)` fp32 output fragments of a
16x8 mma into the `(num_m_mmas, 2 * c_frag_size)` half-precision A
fragments of a 16x16 mma, so an accumulator tile feeds the next mma as
its A operand."""
```

