# Fisher 정보 log det(D-최적)·trace(A-최적)를 차분진화로 최대화해 다음 시험 기동 설계 (`fisher-information-experiment-design`)

- 분류: `gradient-free`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [alphabench/aeroid](../../analyses/alphabench__aeroid.md)

- 근거: [src/aeroid/experiments.py · design_experiment / _criterion_value (np.linalg.slogdet(fim_scaled))](https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/experiments.py)
- 학습에 쓰는 법: 실기·고비용 시뮬 데이터 수집에서 어떤 기동을 날릴지 정보량으로 골라 적은 시험으로 파라미터를 식별한다.
- 함정: 후보 설계마다 민감도 롤아웃이 필요해 평가가 비싸다. seed 로 재현성 확보

