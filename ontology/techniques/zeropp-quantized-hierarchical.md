# ZeRO++ — 블록 양자화 all-gather, 노드 안에 가중치 사본 두는 재매핑(hpZ), all-to-all 기반 양자화 기울기 평균 (`zeropp-quantized-hierarchical`)

- 분류: `parallelism-data`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [ref/microsoft](../../analyses/ref__microsoft.md)

- 근거: [https://arxiv.org/abs/2306.10209 · ZeRO++](https://github.com/ref/microsoft/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2306.10209)
- 효과: claim: 통신량 4배 감소, 384 GPU 최대 2.16x; source: https://arxiv.org/abs/2306.10209; conditions: 저대역 클러스터
- 학습에 쓰는 법: 느린 망·작은 GPU당 배치에서 ZeRO-3.

