# 질문마다 G 개(64) 답을 샘플해 보상을 (r-mean)/std 로 정규화한 상대 이점을 쓰고 가치망(critic)을 없앰 (`grpo-group-baseline`)

- 분류: `optimizer-design`
- 병목: `memory-capacity`, `sample-efficiency`
- 사용 저장소: 1개

다른 이름: 질문마다 G 개(64) 답을 샘플해 보상을 (r-mean)/std 로 정규화한 상대 이점을 쓰고 가치망(critic)을 없앰; KL 은 보상이 아니라 손실에 비편향 추정기로

## 사례

### [ref/deepseek](../../analyses/ref__deepseek.md)

- 근거: [https://arxiv.org/abs/2402.03300 · 4.1 Group Relative Policy Optimization](https://arxiv.org/abs/2402.03300)
- 학습에 쓰는 법: LLM·다중 샘플 가능한 RL 에서 critic 메모리·학습을 제거.
- 함정: β=0.04, lr 1e-6, 최대 1024 토큰, 배치 1024 — 탐색마다 업데이트 1회.

