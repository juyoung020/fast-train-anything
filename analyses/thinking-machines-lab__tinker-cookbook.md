# thinking-machines-lab/tinker-cookbook

- URL: https://github.com/thinking-machines-lab/tinker-cookbook
- commit: `17b46ad987955559cee37195b0ee09f90897e4a0`
- relevance: partial

## 개요

Tinker(원격 LoRA 학습 API) 위의 SFT/RL 레시피. 클라이언트 쪽 비동기 파이프라이닝(forward_backward 와 optim_step 을 같은 클럭에), 미니배치 스트리밍으로 샘플링·학습 겹치기, 정책 지연 한도, 모델 간 LoRA 학습률 이전표.

## 기법

### async-dispatch-no-sync — 배치를 num_substeps 로 나눠 다음 forward_backward 를 앞 결과 기다리기 전에 큐에 넣어 원격 GPU 파이프라인을 꽉 채움

- 분류 `async-pipelining`, 병목 gpu-idle, latency-bound
- 근거: [tinker_cookbook/rl/train.py · train_step](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/rl/train.py)

```
Pipelines ``forward_backward`` and ``optim_step`` so they land on the same
clock cycle, maximizing GPU utilization.
```
- 학습에 쓰는 법: 원격·비동기 학습 API 를 쓸 때 요청을 미리 넣어 둔다.

### streaming-minibatch-rl-train — 궤적이 미니배치만큼 모이면 즉시 forward_backward — 전체 배치 대기 없이 샘플링과 학습을 한 반복 안에서 겹침

- 분류 `training-loop`, 병목 gpu-idle, tail-latency
- 근거: [tinker_cookbook/rl/train.py · StreamMinibatchConfig](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/rl/train.py)
- 학습에 쓰는 법: 롤아웃 길이 꼬리가 긴 LLM RL 에서 학습기가 노는 시간 제거.

### async-rollout-off-policy — sampling_steps_ahead(최대 정책 지연)로 샘플링과 학습을 동시에, 지연은 async/staleness_* 로 기록

- 분류 `training-loop`, 병목 gpu-idle
- 근거: [tinker_cookbook/rl/train.py · AsyncConfig.sampling_steps_ahead](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/rl/train.py)
- 함정: 지연된 데이터는 KL(sample vs train)을 따로 기록해 감시
- 학습에 쓰는 법: 1~수 스텝 off-policy 허용으로 처리량 확보.

### lora-lr-scaling-rule — LoRA 최적 LR ≈ 전체 미세조정의 10배(적합값 9.8), 모델 간에는 보정표 비율로 이전(transfer_lr)

- 분류 `hyperparameter-optimization`, 병목 developer-time, sample-efficiency
- 근거: [tinker_cookbook/hyperparam_utils.py · get_lora_lr_multiplier / transfer_lr](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/hyperparam_utils.py)
- 근거: [https://thinkingmachines.ai/blog/lora/ · LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- 효과: RL 은 rank 1 LoRA 로도 전체 미세조정과 같음; LoRA FLOPs ≈ 전체의 2/3 (Llama-3.1-8B 등)
- 함정: 어텐션에만 LoRA 는 MLP 에만보다 나쁨 — 모든 층에
- 함정: 큰 배치에서 LoRA 격차 커짐
- 학습에 쓰는 법: LR 스윕을 줄이고 RL 미세조정은 아주 낮은 rank 로.

