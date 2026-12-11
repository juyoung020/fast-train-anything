# 연속 롤아웃 + 비동기 보상 계산 + 조기 종료로 동적 샘플링 GPU 유휴 제거 (`seamless-rollout-continuous-async-reward`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [ref/xiaomi](../../analyses/ref__xiaomi.md)

- 근거: [https://arxiv.org/abs/2505.07608 · Seamless Rollout Engine](https://github.com/ref/xiaomi/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2505.07608)
- 효과: claim: 학습 2.29배, 롤아웃 2.61배, 검증 1.96배, GPU 유휴 69.3%→27.7%; source: https://arxiv.org/abs/2505.07608; conditions: 256 H20
- 학습에 쓰는 법: GRPO 동적 샘플링 시 유휴 감소.

