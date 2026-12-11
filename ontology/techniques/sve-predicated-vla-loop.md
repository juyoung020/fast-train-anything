# SVE 길이 무관(VLA) 루프 — svwhilelt 프레디케이트로 꼬리 없이, 고정 길이 타입은 선택 (`sve-predicated-vla-loop`)

- 분류: `simd-intrinsics`
- 병목: `branch-divergence`, `developer-time`
- 사용 저장소: 1개

## 사례

### [ARM-software/acle](../../analyses/ARM-software__acle.md)

- 근거: [main/acle.md · SVE predicate types / Fixed-length SVE types (svptrue_pat_b32(SV_VL16))](https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/main/acle.md)
- 학습에 쓰는 법: Graviton/Grace(Neoverse V1/V2) CPU 시뮬 루프를 꼬리 처리 없이 벡터화
- 함정: SME 스트리밍 모드에서는 벡터 길이(SVL)가 달라짐 — VL에 의존한 버퍼 크기 계산 주의
- 함정: 고정 길이 타입(-msve-vector-bits)은 이식성 포기 대신 구조체·배열에 넣을 수 있음

```
svfloat32_t data = svld1(svptrue_pat_b32(SV_VL16), ptr);
```

