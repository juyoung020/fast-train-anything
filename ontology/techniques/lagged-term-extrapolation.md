# 과도 해석에서 플럭스·점성 등 지연 항을 CN 이면 이전 두 스텝에서 외삽해 비선형 반복 대신 사용 (`lagged-term-extrapolation`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mberto79/XCALibre.jl](../../analyses/mberto79__XCALibre.jl.md)

- 근거: [src/Solve/Solve_2_lagged_terms.jl · LaggedTerms, extrapolate_lagged!](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Solve/Solve_2_lagged_terms.jl)
- 학습에 쓰는 법: 암시적 적분의 비선형 계수를 이전 스텝에서 외삽해 스텝당 비선형 반복을 줄인다.
- 함정: Euler 는 이전 스텝 값 유지, CN 은 dt 이력 가중 외삽 — 첫 스텝은 evaluate() 로 초기화

