# 작은 모델은 RL 대신 큰 모델로부터 on-policy 증류 (`on-policy-distillation-cheaper-than-rl`)

- 분류: `algo-selection`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [ref/alibaba](../../analyses/ref__alibaba.md)

- 근거: [https://arxiv.org/abs/2505.09388 · Strong-to-Weak Distillation](https://github.com/ref/alibaba/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2505.09388)
- 효과: claim: Qwen3-8B RL 17,920 GPU시간 vs 증류 1,800, 성능 더 좋음; source: https://arxiv.org/abs/2505.09388; conditions: ''
- 학습에 쓰는 법: 계열 모델 학습 비용 1/10.

