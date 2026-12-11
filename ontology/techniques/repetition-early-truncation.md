# 연속 3,000 토큰이 모두 확률 0.99 초과면 롤아웃 조기 종료 (`repetition-early-truncation`)

- 분류: `scheduling-batching`
- 병목: `tail-latency`
- 사용 저장소: 1개

## 사례

### [ref/minimax](../../analyses/ref__minimax.md)

- 근거: [https://arxiv.org/abs/2506.13585 · early truncation](https://github.com/ref/minimax/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2506.13585)
- 학습에 쓰는 법: 반복 루프에 빠진 롤아웃이 GPU 를 잡아먹지 않게.

