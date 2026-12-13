# Store observations as bf16 (truncate upper 16 bits), converting 8 at a time with AVX2 (`bf16-obs-storage`)

- Category: `precision`
- Bottleneck: `memory-bandwidth`, `pcie-transfer`
- Repositories: 1

Also known as: Store observations as bf16 (truncating the upper 16 bits), converting 8 at a time with AVX2

## Cases

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- Evidence: [src/pufferenv.h · f32_to_bf16, store_f32x8_as_bf16 (_mm256_srli_epi32 + _mm_packus_epi32)](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferenv.h), [ocean/breakout/breakout.cu · Obs is always bf16](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/ocean/breakout/breakout.cu)
- Use in training: Halves the rollout buffer and H2D transfer volume; expand with a cast kernel if training precision is fp32
- Pitfalls: Truncation without rounding - normalize precision-sensitive observations (large absolute coordinates) before storing

```
__m256i vi = _mm256_srli_epi32(_mm256_castps_si256(v), 16);
_mm_storeu_si128((__m128i*)dst, _mm_packus_epi32(lo, hi));
```

