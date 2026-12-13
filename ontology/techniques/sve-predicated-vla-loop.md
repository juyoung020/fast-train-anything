# SVE vector-length-agnostic (VLA) loop with svwhilelt predicates, no tail; fixed-length types optional (`sve-predicated-vla-loop`)

- Category: `simd-intrinsics`
- Bottleneck: `branch-divergence`, `developer-time`
- Repositories: 1

Also known as: SVE vector-length-agnostic (VLA) loops - no tail thanks to svwhilelt predicates; fixed-length types optional

## Cases

### [ARM-software/acle](../../analyses/ARM-software__acle.md)

- Evidence: [main/acle.md · SVE predicate types / Fixed-length SVE types (svptrue_pat_b32(SV_VL16))](https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/main/acle.md)
- Use in training: Vectorize Graviton/Grace (Neoverse V1/V2) CPU sim loops without tail handling
- Pitfalls: Vector length (SVL) differs in SME streaming mode - careful with VL-dependent buffer sizing
- Pitfalls: Fixed-length types (-msve-vector-bits) give up portability but can live in structs/arrays

```
svfloat32_t data = svld1(svptrue_pat_b32(SV_VL16), ptr);
```

