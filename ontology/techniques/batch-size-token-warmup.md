# 배치를 첫 500B 토큰 동안 16M→64M 토큰으로 증가 (`batch-size-token-warmup`)

- 분류: `hyperparameter-optimization`
- 병목: `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [ref/zhipu](../../analyses/ref__zhipu.md)

- 근거: [https://arxiv.org/abs/2508.06471 · batch size warmup](https://github.com/ref/zhipu/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2508.06471)
- 학습에 쓰는 법: Muon(업데이트 RMS 0.2) 사전학습과 함께.

