# 무작위 범위 탐색(멱반복 옵션)으로 저랭크 기저 (`randomized-svd-basis`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 무작위 SVD(Halko)로 저차 기저 추출 / 무작위 범위 탐색(멱반복 옵션)으로 저랭크 기저

## 사례

### [dynamicslab/pysensors](../../analyses/dynamicslab__pysensors.md)

- 근거: [pysensors/basis/_svd.py · SVD(TruncatedSVD, algorithm="randomized")](https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/basis/_svd.py)
- 학습에 쓰는 법: 큰 스냅샷 행렬(시뮬 상태 기록)에서 POD 기저를 전체 SVD 없이 얻어 축소 관측·축소 모델에 쓴다.
- 함정: 무작위라 seed 고정 없으면 기저·센서 결과가 실행마다 달라질 수 있음

### [pymor/pymor](../../analyses/pymor__pymor.md)

- 근거: [src/pymor/algorithms/rand_la.py · RandomizedRangeFinder](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/rand_la.py)
- 학습에 쓰는 법: 큰 스냅샷 행렬의 기저를 O(mnk) 로 근사해 ROM·정책 압축 전처리 비용을 줄인다.
- 함정: 특이값 감쇠가 느리면 power_iterations 필요(수반 연산자 요구)

