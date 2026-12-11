# 대리모델 제안 사이에 무작위 설정을 확률적으로 끼워 넣기 (`interleaved-random-configs`)

- 분류: `gradient-free`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- 근거: [smac/random_design/probability_design.py · ProbabilityRandomDesign](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/random_design/probability_design.py), [smac/acquisition/maximizer/local_and_random_search.py · LocalAndSortedRandomSearch (Random configurations are interleaved)](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/acquisition/maximizer/local_and_random_search.py)
- 학습에 쓰는 법: HPO 루프에서 일정 비율(예 20 %)은 무작위 설정으로 탐색해 대리모델 편향에 갇히지 않게 한다.
- 함정: 대리모델 예측이 상수에 가까워지는 경우(정보 없는 모델)에 탐색이 멈추는 것을 막는 장치. 확률을 0 으로 두면 수렴 보장 잃음

