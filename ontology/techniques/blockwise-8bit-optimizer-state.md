# Adam 1·2차 모멘트를 블록별 동적 분위수 8비트로 저장하고 커널 안에서 풀고 다시 양자화 (`blockwise-8bit-optimizer-state`)

- 분류: `memory-saving`
- 병목: `memory-bandwidth`, `optimizer-state-memory`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [bitsandbytes-foundation/bitsandbytes](../../analyses/bitsandbytes-foundation__bitsandbytes.md)

- 근거: [csrc/kernels.cu · kOptimizerStatic8bit2StateBlockwise](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/kernels.cu)
- 학습에 쓰는 법: 전체 파인튜닝·정책망 학습에서 옵티마이저 상태를 fp32 8바이트 → 2바이트/파라미터로 줄인다
- 함정: NaN/Inf 기울기 원소는 상태를 0 으로(건너뜀)
- 함정: 블록 absmax 는 갱신 후 다시 축약해야 하므로 블록 단위 동기화 2회

```
s2_vals[j] = smem_quantiles2[lane_id][c2s[j]] * absmax2[i / BLOCK_SIZE];
s2_vals[j] = (s2_vals[j] * beta2) + (((1.0f - beta2) * g_val * g_val));
s1_vals[j] = smem_quantiles1[lane_id][c1s[j]] * absmax1[i / BLOCK_SIZE];
new_local_abs_max1 = BlockReduce1(reduce1).Reduce(new_local_abs_max1, BNB_MAX_OP);
```

