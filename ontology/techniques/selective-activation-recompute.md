# 활성 저장 vs 재계산 트레이드오프를 FLOPs·메모리로 계산 (`selective-activation-recompute`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `compute-bound`, `memory-capacity`
- 사용 저장소: 8개

다른 이름: 값싼 활성(GELU·LayerNorm 출력)만 역전파 때 다시 계산하고 버퍼는 층 간 공유 / 모든 RMSNorm 과 MLA 업프로젝션, MoE SwiGLU 출력은 저장하지 않고 역전파에서 재계산 / 블록별 remat 정책(저장 영역·재계산 영역·CPU 오프로드·양자화 저장)을 선언적으로 지정, 블록 FQN별 덮어쓰기 / 세밀 재계산 — MLA up-proj·SwiGLU·LayerNorm 만 재계산 / 어텐션 코어 등 메모리 크고 FLOP 적은 부분만 재계산(recompute-granularity selective), RNG 상태 추적기로 dropout 재현 / 연산 단위 SAC 정책 — mm·_scaled_mm·플래시 어텐션·reduce_scatter 출력만 저장(MUST_SAVE), 나머지는 재계산 / 체크포인트 중 어텐션 출력만 저장하고 나머지 재계산 / 활성 저장 vs 재계산 트레이드오프를 FLOPs·메모리로 계산

## 사례

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/tensor_parallel/random.py · CudaRNGStatesTracker / CheckpointWithoutOutput](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/tensor_parallel/random.py)
- 학습에 쓰는 법: 활성 메모리가 병목일 때 전체 재계산 대신 선택적 재계산부터.
- 함정: 재계산 시 TP 랭크별 RNG 상태를 정확히 복원해야 dropout이 일치.

### [facebookresearch/lingua](../../analyses/facebookresearch__lingua.md)

- 근거: [lingua/distributed.py · default_no_recompute_ops / get_default_policy](https://github.com/facebookresearch/lingua/blob/437d680e521873bb5971067148a69587790da853/lingua/distributed.py)
- 학습에 쓰는 법: 비싼 GEMM·어텐션·통신 결과만 남기고 원소별 연산은 다시 계산해 메모리를 줄인다.

```
return (CheckpointPolicy.MUST_SAVE if func in no_recompute_ops
        else CheckpointPolicy.PREFER_RECOMPUTE)
```

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [docs/source/reducing_memory_usage.md · Selective activation checkpointing](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md)
- 학습에 쓰는 법: 긴 문맥에서 가장 비싼 어텐션 재계산만 피해 체크포인트 감속 대부분을 회수(층당 hidden 크기 텐서 1개 추가)
- 함정: 비재진입(non-reentrant) 체크포인트 강제

### [jax-ml/scaling-book](../../analyses/jax-ml__scaling-book.md)

- 근거: [transformers.md · gradient checkpointing / rematerialization 절](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/transformers.md)
- 학습에 쓰는 법: 긴 시퀀스 정책 학습에서 어느 활성을 버릴지 FLOPs 비용으로 결정

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [train_gpt2.cu · fill_in_activation_sizes (recompute 0|1|2), gpt2_backward (gelu_forward 재호출)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu)
- 학습에 쓰는 법: 메모리가 배치 크기를 막을 때 matmul 아닌 원소별 활성부터 재계산 대상으로.
- 함정: 기본값 recompute=1(GELU만). LayerNorm까지(2)는 추가 계산.

```
// if recompute >= 1 then we will recompute gelu_forward during backward and use this as scratch buffer
tensors[11] = TENSOR_SPEC(data->fch_gelu, (recompute < 1) ? L * B * T * 4*C : B * T * 4*C);
```

### [pytorch/torchtitan](../../analyses/pytorch__torchtitan.md)

- 근거: [torchtitan/distributed/activation_remat.py · BlockRematOverride / block_policy (save_regions, recompute_regions, offload_regions, quantization)](https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/distributed/activation_remat.py)
- 학습에 쓰는 법: 층마다 다른 재계산·오프로드 정책 — 앞쪽 블록만 오프로드 등.
- 함정: 양자화 저장은 수치를 바꾼다(주석: Changes numerics).

### [ref/deepseek](../../analyses/ref__deepseek.md)

- 근거: [https://arxiv.org/abs/2412.19437 · 3.2.3 Recomputation](https://github.com/ref/deepseek/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2412.19437)
- 학습에 쓰는 법: 싼 연산만 골라 재계산.

### [ref/nvidia](../../analyses/ref__nvidia.md)

- 근거: [https://arxiv.org/html/2603.07685v2 · 4.1.4 Table 4](https://github.com/ref/nvidia/blob/0000000000000000000000000000000000000000/https://arxiv.org/html/2603.07685v2)
- 효과: claim: GPU당 42.4 GB 절약, 계산 오버헤드 5% 미만; source: https://arxiv.org/html/2603.07685v2; conditions: DeepSeek-V3 256 GPU
- 학습에 쓰는 법: 싼 연산만 골라 재계산.

