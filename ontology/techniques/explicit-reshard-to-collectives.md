# 전파 뒤 피연산자 분할이 연산 요구와 다른 곳에 명시적 reshard 를 넣고 (`explicit-reshard-to-collectives`)

- 분류: `communication-overlap`
- 병목: `communication`
- 사용 저장소: 1개

다른 이름: 전파 뒤 피연산자 분할이 연산 요구와 다른 곳에 명시적 reshard 를 넣고, reshard 를 all-gather·all-to-all·reduce-scatter 등 집합통신으로 하강

## 사례

### [openxla/shardy](../../analyses/openxla__shardy.md)

- 근거: [shardy/dialect/sdy/transforms/export/insert_explicit_reshards.cc · InsertExplicitReshardsPass](https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/shardy/dialect/sdy/transforms/export/insert_explicit_reshards.cc), [shardy/dialect/sdy/transforms/export/reshard_to_collectives.cc · ReshardToCollectivesPass](https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/shardy/dialect/sdy/transforms/export/reshard_to_collectives.cc)
- 학습에 쓰는 법: 분산 학습 그래프의 통신 위치를 IR 수준에서 눈으로 확인·조정
- 함정: 암시적 재분할은 분할기가 비효율 통신을 고를 수 있음 — 명시화해 IR 에서 통신을 보이게

