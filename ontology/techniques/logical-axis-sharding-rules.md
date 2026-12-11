# 텐서 축에 논리 이름(batch, embed, mlp...)을 달고 우선순위 규칙으로 data/model 메시 축에 매핑 (`logical-axis-sharding-rules`)

- 분류: `multi-device`
- 병목: `communication`, `developer-time`
- 사용 저장소: 2개

다른 이름: linen.partitioning: 논리 축 이름→메시 축 규칙 / 텐서 축에 논리 이름(batch, embed, mlp...)을 달고 우선순위 규칙으로 data/model 메시 축에 매핑

## 사례

### [google-research/t5x](../../analyses/google-research__t5x.md)

- 근거: [t5x/partitioning.py · standard_logical_axis_rules, PjitPartitioner](https://github.com/google-research/t5x/blob/2045b332cf19887885a74ef1bd6b2adb2a7ca634/t5x/partitioning.py)
- 학습에 쓰는 법: 모델 코드 수정 없이 규칙만 바꿔 샤딩 실험

### [google/flax](../../analyses/google__flax.md)

- 근거: [flax/linen/partitioning.py · with_sharding_constraint, logical_axis_rules](https://github.com/google/flax/blob/485e81854669c5464699cec8fb982a67977d5e75/flax/linen/partitioning.py)
- 학습에 쓰는 법: 샤딩 규칙 실험

