# 파라미터 스윕에서 직전 해로 다음 풀이 웜스타트(연속법) (`param-sweep-warm-start`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [peterdsharpe/AeroSandbox](../../analyses/peterdsharpe__AeroSandbox.md)

- 근거: [aerosandbox/optimization/opti.py · Opti.solve_sweep (update_initial_guesses_between_solves → set_initial_from_sol)](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/optimization/opti.py)
- 학습에 쓰는 법: 비행 조건 격자에서 트림·최적 궤적 데이터셋을 만들 때 이웃 해로 시작하면 반복이 준다.
- 함정: 스윕이 직렬(Running optimization sweep in serial)

