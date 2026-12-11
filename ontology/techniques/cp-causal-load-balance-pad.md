# 컨텍스트 병렬 시 시퀀스를 cp·2·tp 배수로 패딩하고 앞뒤 조각을 짝지어 인과 어텐션 작업량 균등화 (`cp-causal-load-balance-pad`)

- 분류: `parallelism-model`
- 병목: `load-imbalance`
- 사용 저장소: 1개

## 사례

### [NVIDIA-NeMo/RL](../../analyses/NVIDIA-NeMo__RL.md)

- 근거: [docs/design-docs/sequence-packing-and-dynamic-batching.md · Understanding CP Load balancing](https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/design-docs/sequence-packing-and-dynamic-batching.md)
- 학습에 쓰는 법: 긴 시퀀스를 여러 GPU 로 나눌 때 인과 마스크 때문에 생기는 랭크 간 불균형을 없앤다
- 함정: 단순히 앞뒤로 자르면 뒤쪽 랭크가 인과 마스크 아래 삼각형 대부분을 계산

