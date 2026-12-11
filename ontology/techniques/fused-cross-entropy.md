# 온라인 softmax로 최대·합을 한 번에 구하고 손실과 dlogits를 같은 커널에서 써서 정규화된 확률 텐서를 만들지 않음 (`fused-cross-entropy`)

- 분류: `kernel-fusion`
- 병목: `activation-memory`, `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: lm_head를 FP8로 계산해 e4m3 로짓을 쓰고, NVRTC CUDA 커널 1개가 softcap·MTP 손실과 e5m2 로짓 기울기를 한 패스로 / 온라인 softmax로 최대·합을 한 번에 구하고 손실과 dlogits를 같은 커널에서 써서 정규화된 확률 텐서를 만들지 않음

## 사례

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- 근거: [track_1_short/perf/kernels/cross_entropy.py · CE_KERNEL_SOURCE](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/cross_entropy.py)
- 학습에 쓰는 법: 큰 출력층 손실은 로짓을 남기지 않는 단일 패스 커널로.
- 함정: sigmoid 캐시는 fp16 — bf16은 1-σ를 0으로 반올림.
- 함정: softcap 상한 A로 고정 최대값 LSE를 써 온라인 최대 생략(softcap이 상한을 보장할 때만).

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [llmc/fused_classifier.cuh · prepare_softmax_blockwide3 / fused_classifier_kernel5](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/fused_classifier.cuh)
- 학습에 쓰는 법: 어휘가 큰 LM·이산 행동 수가 큰 정책의 손실은 (B·T·V) 확률을 저장하지 말고 손실+기울기를 한 커널로.
- 함정: 로짓을 제자리에서 기울기로 덮어쓰므로 손실 계산 뒤 __syncthreads 필수(주석: 없으면 exp(90+) 로 inf 손실).
- 함정: 블록 순서를 뒤집어(gridDim.x - blockIdx.x - 1) 직전 matmul이 남긴 L2 데이터를 먼저 쓴다.

```
thread_maxval = fmaxf(thread_maxval, v);
thread_sumval *= expf((old_maxval - thread_maxval));
thread_sumval += expf(v - thread_maxval);
...
float indicator = (element == ix) ? 1.0f : 0.0f;
packed_logits_vec[k] = (floatX)((prob - indicator) * dloss);
```

