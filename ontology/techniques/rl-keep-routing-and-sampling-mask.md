# MoE RL 에서 샘플링 때의 전문가 경로와 top-p/top-k 마스크를 학습 forward 에 그대로 재사용, 정책 괴리 큰 음수 이점 서열은 마스킹, KL 은 중요도 보정 비편향 추정 (`rl-keep-routing-and-sampling-mask`)

- 분류: `optimizer-design`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [ref/deepseek](../../analyses/ref__deepseek.md)

- 근거: [https://arxiv.org/abs/2512.02556 · GRPO stabilization (Keep Routing, Keep Sampling Mask, Off-Policy Sequence Masking)](https://github.com/ref/deepseek/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2512.02556)
- 효과: claim: 사후 RL 계산이 사전학습의 10% 초과에서도 안정; source: https://arxiv.org/abs/2512.02556; conditions: V3.2
- 학습에 쓰는 법: 롤아웃 엔진과 학습 엔진 불일치로 인한 off-policy 오차를 줄인다.

