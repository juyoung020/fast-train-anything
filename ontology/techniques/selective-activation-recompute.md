# 어텐션 코어 등 메모리 크고 FLOP 적은 부분만 재계산(recompute-granularity selective), RNG 상태 추적기로 dropout 재현 (`selective-activation-recompute`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `memory-capacity`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 값싼 활성(GELU·LayerNorm 출력)만 역전파 때 다시 계산하고 버퍼는 층 간 공유 / 어텐션 코어 등 메모리 크고 FLOP 적은 부분만 재계산(recompute-granularity selective), RNG 상태 추적기로 dropout 재현

## 사례

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/tensor_parallel/random.py · CudaRNGStatesTracker / CheckpointWithoutOutput](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/tensor_parallel/random.py)
- 학습에 쓰는 법: 활성 메모리가 병목일 때 전체 재계산 대신 선택적 재계산부터.
- 함정: 재계산 시 TP 랭크별 RNG 상태를 정확히 복원해야 dropout이 일치.

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [train_gpt2.cu · fill_in_activation_sizes (recompute 0|1|2), gpt2_backward (gelu_forward 재호출)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu)
- 학습에 쓰는 법: 메모리가 배치 크기를 막을 때 matmul 아닌 원소별 활성부터 재계산 대상으로.
- 함정: 기본값 recompute=1(GELU만). LayerNorm까지(2)는 추가 계산.

```
// if recompute >= 1 then we will recompute gelu_forward during backward and use this as scratch buffer
tensors[11] = TENSOR_SPEC(data->fch_gelu, (recompute < 1) ? L * B * T * 4*C : B * T * 4*C);
```

