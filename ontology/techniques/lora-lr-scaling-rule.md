# LoRA 최적 LR ≈ 전체 미세조정의 10배(적합값 9.8), 모델 간에는 보정표 비율로 이전(transfer_lr) (`lora-lr-scaling-rule`)

- 분류: `hyperparameter-optimization`
- 병목: `developer-time`, `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [thinking-machines-lab/tinker-cookbook](../../analyses/thinking-machines-lab__tinker-cookbook.md)

- 근거: [tinker_cookbook/hyperparam_utils.py · get_lora_lr_multiplier / transfer_lr](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/hyperparam_utils.py), [https://thinkingmachines.ai/blog/lora/ · LoRA Without Regret](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/https://thinkingmachines.ai/blog/lora/)
- 효과: claim: RL 은 rank 1 LoRA 로도 전체 미세조정과 같음; LoRA FLOPs ≈ 전체의 2/3; source: https://thinkingmachines.ai/blog/lora/; conditions: Llama-3.1-8B 등
- 학습에 쓰는 법: LR 스윕을 줄이고 RL 미세조정은 아주 낮은 rank 로.
- 함정: 어텐션에만 LoRA 는 MLP 에만보다 나쁨 — 모든 층에
- 함정: 큰 배치에서 LoRA 격차 커짐

