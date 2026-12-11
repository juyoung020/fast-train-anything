# ZeRO all-gather 를 반복 시작에 데이터 적재와 겹쳐 미리, reduce-scatter 는 모델 청크 역전파마다 즉시 (`dp-allgather-prefetch-rs-per-chunk`)

- 분류: `communication-overlap`
- 병목: `communication`
- 사용 저장소: 1개

## 사례

### [ref/bytedance](../../analyses/ref__bytedance.md)

- 근거: [https://arxiv.org/abs/2402.15627 · Data parallelism overlap](https://github.com/ref/bytedance/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2402.15627)
- 효과: claim: 통신 시간 1/(2·vpp_size), 누적 +11.8% MFU; source: https://arxiv.org/abs/2402.15627; conditions: 175B
- 학습에 쓰는 법: 분산 옵티마이저 통신을 계산 뒤로.

