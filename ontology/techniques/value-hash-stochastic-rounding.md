# 확률적 반올림 난수를 상태 RNG 대신 값 4개의 비트+위치를 곱·xorshift 해시해 생성 — 결정적이고 상태 없음 (`value-hash-stochastic-rounding`)

- 분류: `low-precision-training`
- 병목: `memory-bandwidth`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/TileKernels](../../analyses/deepseek-ai__TileKernels.md)

- 근거: [tile_kernels/quant/stochastic_rounding.py · rbits_hash_cuda](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/stochastic_rounding.py)
- 학습에 쓰는 법: 저정밀 가중치·옵티마이저 갱신에 확률적 반올림을 RNG 상태 메모리 없이.
- 함정: 같은 값·같은 위치면 같은 난수 — 재현성은 얻고 상관은 생길 수 있음.

```
h += T.reinterpret(values[0], T.uint32) * _MAGIC[0]
...
h = h ^ (h >> 23); h = h * _MAGIC_A; h = h ^ (h >> 16)
res[0] = h * _MAGIC_B; res[0] = res[0] ^ (res[0] >> 11)
```

