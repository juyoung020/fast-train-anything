# Implement Vec4/Mat44 with SSE4.1, AVX, NEON, RVV intrinsics in one source; exact difference of products with FMA (Kahan-style error compensation) (`simd-intrinsics`)

- Category: `simd-intrinsics`
- Bottleneck: `instruction-throughput`, `numerical-drift`
- Repositories: 1

Also known as: Vec4/Mat44 implemented in one source with SSE4.1/AVX/NEON/RVV intrinsics; exact difference of products with FMA (Kahan-style error compensation)

## Cases

### [jrouwe/JoltPhysics](../../analyses/jrouwe__JoltPhysics.md)

- Evidence: [Jolt/Math/Vec4.inl · Vec4::sFusedMultiplyAdd](https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Math/Vec4.inl), [Jolt/Math/Vec4.inl · DifferenceOfProducts (cd = c*d; err = fma(-c,d,cd); dop = fma(a,b,-cd))](https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Math/Vec4.inl)
- Use in training: CPU sim 3D math as 4-wide SIMD, same code on ARM (NEON)
- Pitfalls: Toggling FMA changes result bits, affecting cross-platform determinism; in determinism mode platform flags must match (estimate)

```
return _mm_fmadd_ps(inMul1.mValue, inMul2.mValue, inAdd.mValue);   // SSE
return vfmaq_f32(inAdd.mValue, inMul1.mValue, inMul2.mValue);       // NEON
Vec4 err = Vec4::sFusedMultiplyAdd(-inC, inD, cd); Vec4 dop = Vec4::sFusedMultiplyAdd(inA, inB, -cd); return dop + err;
```

