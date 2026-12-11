# Adam 1·2차 모멘트를 블록별 스케일 + 동적 코드표(qmap) 8비트/4비트 또는 FP8 로 저장, 갱신은 FP32 로 풀어 lerp 후 재양자화하는 단일 파라미터 함수를 torch.compile(fullgraph) (`quantized-optimizer-state`)

- 분류: `memory-saving`
- 병목: `memory-bandwidth`, `optimizer-state-memory`
- 사용 저장소: 2개

다른 이름: Adam 1·2차 모멘트를 블록별 동적 분위수 8비트로 저장하고 커널 안에서 풀고 다시 양자화 / Adam 1·2차 모멘트를 블록별 스케일 + 동적 코드표(qmap) 8비트/4비트 또는 FP8 로 저장, 갱신은 FP32 로 풀어 lerp 후 재양자화하는 단일 파라미터 함수를 torch.compile(fullgraph)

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

### [pytorch/ao](../../analyses/pytorch__ao.md)

- 근거: [torchao/optim/subclass_8bit.py · OptimState8bit](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/optim/subclass_8bit.py), [torchao/optim/adam.py · single_param_adam](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/optim/adam.py)
- 효과: claim: ViT-H 피크 메모리 12.23GB → 8.33GB(8비트) / 7.72GB(4비트), 처리량 유사; source: torchao/optim/README.md; conditions: 4070Ti SUPER, BF16 AMP, 배치 8
- 학습에 쓰는 법: 큰 정책·가치망 학습에서 옵티마이저 상태 메모리를 2~4배 줄여 배치·모델을 키운다
- 함정: 4비트는 논문의 2차 모멘트 rank-1 정규화를 구현 안 함
- 함정: FP8 옵티마이저는 CC 8.9 이상
- 함정: 파라미터마다 따로 compile 된 함수를 호출 — 융합된 foreach 커널보다 발사가 많을 수 있음(추정)

```
torch.compile(single_param_adam, fullgraph=True, dynamic=False)(...)
exp_avg_f32 = exp_avg.float().lerp(grad_f32, 1 - beta1)
exp_avg_sq_f32 = exp_avg_sq.float().lerp(grad_f32.square(), 1 - beta2)
```

