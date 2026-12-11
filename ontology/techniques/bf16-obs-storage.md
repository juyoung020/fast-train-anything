# 관측을 bf16 으로 저장(상위 16비트 절단), AVX2 로 8개씩 변환 (`bf16-obs-storage`)

- 분류: `precision`
- 병목: `memory-bandwidth`, `pcie-transfer`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- 근거: [src/pufferenv.h · f32_to_bf16, store_f32x8_as_bf16 (_mm256_srli_epi32 + _mm_packus_epi32)](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferenv.h), [ocean/breakout/breakout.cu · Obs is always bf16](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/ocean/breakout/breakout.cu)
- 학습에 쓰는 법: 롤아웃 버퍼·H2D 전송량을 절반으로; 학습 정밀도가 fp32 면 cast 커널로 확장
- 함정: 반올림 없는 절단 — 정밀도 민감 관측(큰 절대좌표)은 정규화 후 저장

```
__m256i vi = _mm256_srli_epi32(_mm256_castps_si256(v), 16);
_mm_storeu_si128((__m128i*)dst, _mm_packus_epi32(lo, hi));
```

