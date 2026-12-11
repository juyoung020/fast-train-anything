# 학습은 BF16, 롤아웃은 매 정책 갱신 때 블록 FP8 양자화한 가중치로 (`fp8-rollout-bf16-train`)

- 분류: `low-precision-training`
- 병목: `memory-bandwidth`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [ref/zhipu](../../analyses/ref__zhipu.md)

- 근거: [https://arxiv.org/abs/2508.06471 · slime mixed precision](https://github.com/ref/zhipu/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2508.06471)
- 학습에 쓰는 법: 롤아웃 처리량 상승.
- 함정: 학습-추론 확률 불일치 증가 — IS 보정 필요

