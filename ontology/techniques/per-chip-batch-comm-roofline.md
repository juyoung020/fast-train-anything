# 통신 한계 판정식: bf16 matmul 은 토큰 배치>240 이어야 계산 묶임, FSDP/DP 는 장치당 배치 < 2550/M_X 면 통신 묶임, TP 는 Y > M_Y·F/2550, 최적 FSDP X=sqrt(B/F·M_X/M_Y·N) (`per-chip-batch-comm-roofline`)

- 분류: `diagnose`
- 병목: `communication`, `measurement-error`
- 사용 저장소: 1개

## 사례

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://jax-ml.github.io/scaling-book/roofline/ · Takeaway](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://jax-ml.github.io/scaling-book/roofline/), [https://jax-ml.github.io/scaling-book/training/ · Takeaways](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://jax-ml.github.io/scaling-book/training/)
- 학습에 쓰는 법: 병렬 전략·배치 크기를 계산으로 먼저 정함

