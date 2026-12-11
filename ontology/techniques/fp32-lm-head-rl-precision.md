# RL 에서 학습·추론 토큰 확률 불일치를 LM 출력층 FP32 로 해결 (`fp32-lm-head-rl-precision`)

- 분류: `precision`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [ref/minimax](../../analyses/ref__minimax.md)

- 근거: [https://arxiv.org/abs/2506.13585 · precision mismatch](https://github.com/ref/minimax/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2506.13585)
- 효과: claim: 학습-추론 확률 상관 약 0.9→0.99, 보상 상승 회복; source: https://arxiv.org/abs/2506.13585; conditions: ''
- 학습에 쓰는 법: RL 보상이 안 오를 때 첫 점검 항목.

