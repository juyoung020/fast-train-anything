# Vec4/Mat44 를 SSE4.1·AVX·NEON·RVV 인트린식으로 한 소스에 구현, FMA 사용 시 정확한 차곱(Kahan식 오차 보정) (`simd-intrinsics`)

- 분류: `simd-intrinsics`
- 병목: `instruction-throughput`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [jrouwe/JoltPhysics](../../analyses/jrouwe__JoltPhysics.md)

- 근거: [Jolt/Math/Vec4.inl · Vec4::sFusedMultiplyAdd](https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Math/Vec4.inl), [Jolt/Math/Vec4.inl · DifferenceOfProducts (cd = c*d; err = fma(-c,d,cd); dop = fma(a,b,-cd))](https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Math/Vec4.inl)
- 학습에 쓰는 법: CPU 시뮬의 3D 수학을 4-wide SIMD 로, ARM(NEON)에서도 같은 코드
- 함정: FMA 켜고 끄면 결과 비트가 달라져 플랫폼 간 결정성에 영향 — 결정성 모드에선 플랫폼 플래그를 맞춰야 함(추정)

```
return _mm_fmadd_ps(inMul1.mValue, inMul2.mValue, inAdd.mValue);   // SSE
return vfmaq_f32(inAdd.mValue, inMul1.mValue, inMul2.mValue);       // NEON
Vec4 err = Vec4::sFusedMultiplyAdd(-inC, inD, cd); Vec4 dop = Vec4::sFusedMultiplyAdd(inA, inB, -cd); return dop + err;
```

