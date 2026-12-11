# 새 크기 버킷의 autotune 은 이미 측정한 이웃 버킷 승자에서 파라미터 1~2개만 바꾼 후보만 측정 (`autotune-neighborhood-search`)

- 분류: `autotuning`
- 병목: `developer-time`, `gpu-idle`, `straggler`
- 사용 저장소: 1개

## 사례

### [axolotl-ai-cloud/axolotl](../../analyses/axolotl-ai-cloud__axolotl.md)

- 근거: [src/axolotl/integrations/kernels/autotune_neighborhood.py · nearest_winner / _distance](https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/src/axolotl/integrations/kernels/autotune_neighborhood.py)
- 학습에 쓰는 법: 입력 크기가 계속 바뀌는 커널(라우팅 행 수 등)의 런타임 튜닝 비용을 줄인다
- 함정: NVFP4 변형은 전체 격자가 100개 넘는 후보 — 전부 재면 한 랭크씩 벤치마크하는 동안 EP 동료가 대기

```
Winners barely move between buckets of the same (N, K) ... once an autotuner holds a winner
for a key that differs only in the bucketed arguments, a new key only benchmarks configs within
distance parameter changes of that winner (distance 1 = vary one of BLOCK_M/BLOCK_N/BLOCK_K/num_warps/num_stages)
BUCKET_KEYS = ("M_BUCKET", "B_BIN", "M")
```

