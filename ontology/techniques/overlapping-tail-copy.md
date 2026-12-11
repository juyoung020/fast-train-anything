# 꼬리 바이트를 앞·뒤에서 겹치는 두 번의 넓은 적재·저장으로 처리(바이트 루프 제거) (`overlapping-tail-copy`)

- 분류: `simd-intrinsics`
- 병목: `branch-divergence`, `instruction-throughput`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [openucx/ucx](../../analyses/openucx__ucx.md)

- 근거: [src/ucs/arch/x86_64/cpu_nt_avx2.inl · ucs_x86_avx2_nt_tail_copy](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucs/arch/x86_64/cpu_nt_avx2.inl)
- 학습에 쓰는 법: SIMD 커널의 나머지 원소 처리를 스칼라 루프 대신 마지막 벡터를 겹쳐 처리
- 함정: 겹치는 저장이라 dst·src 가 겹치는 memmove 상황에는 쓰면 안 됨

```
if (len >= 32) {
    y0 = _mm256_loadu_si256(src);
    y1 = _mm256_loadu_si256(UCS_PTR_BYTE_OFFSET(src, len - 32));
    _mm256_store_si256(dst, y0);
    _mm256_storeu_si256((__m256i *)UCS_PTR_BYTE_OFFSET(dst, len - 32), y1);
```

