# 배치의 몇 배 크기 버킷 안에서만 길이 정렬해 패딩 줄이기 (`length-bucketed-batching`)

- 분류: `data-pipeline`
- 병목: `compute-bound`, `dataloader-stall`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/peft](../../analyses/huggingface__peft.md)

- 근거: [method_comparison/MetaMathQA/README.md · Bucketing (BucketIterator)](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/method_comparison/MetaMathQA/README.md)
- 효과: claim: 배치 4, 버킷 80 에서 학습 시간 25% 단축, 학습 손실은 약간만 낮아짐; source: method_comparison/MetaMathQA/README.md; conditions: MetaMathQA, Llama-3.2-3B
- 학습에 쓰는 법: 길이가 제각각인 에피소드·시퀀스를 배치할 때 패딩 낭비를 줄인다
- 함정: 전체 정렬은 순서 편향(짧은 것부터 학습) → 버킷 내부만 정렬

