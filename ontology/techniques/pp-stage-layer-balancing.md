# PP 첫·마지막 스테이지에서 트랜스포머 층 하나씩 빼서 임베딩·출력층 메모리·계산 균형, 마이크로배치 수 N 을 스테이지 수와 무관하게 (`pp-stage-layer-balancing`)

- 분류: `parallelism-model`
- 병목: `load-imbalance`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [ref/meta](../../analyses/ref__meta.md)

- 근거: [https://arxiv.org/abs/2407.21783 · 3.3.2 Pipeline parallelism improvements](https://github.com/ref/meta/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2407.21783)
- 효과: claim: 불필요 텐서 즉시 해제와 함께 8K 토큰 사전학습을 활성화 재계산 없이; source: https://arxiv.org/abs/2407.21783; conditions: 405B
- 학습에 쓰는 법: PP 끝단 불균형 해소.

