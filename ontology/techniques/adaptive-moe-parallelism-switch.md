# 매 반복 adaptive_r 로 DP/EP/MP 조합을 바꿔도 가중치 재배치 비용이 없게 배치 (`adaptive-moe-parallelism-switch`)

- 분류: `parallelism-model`
- 병목: `communication`, `load-imbalance`
- 사용 저장소: 1개

## 사례

### [microsoft/Tutel](../../analyses/microsoft__Tutel.md)

- 근거: [tutel/impls/moe_layer.py · adaptive_r](https://github.com/microsoft/Tutel/blob/f6610fd55b6b694ad9f033306b87cf37468f87c3/tutel/impls/moe_layer.py)
- 학습에 쓰는 법: 라우팅 부하가 바뀌는 MoE 에서 단계별로 통신이 적은 병렬화 선택.

