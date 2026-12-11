# 컴포넌트마다 해석적 편미분 + 희소 패턴(rows/cols) 선언 (`analytic-sparse-partials`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/openconcept](../../analyses/mdolab__openconcept.md)

- 근거: [openconcept/atmospherics/temperature_comp.py · compute_partials](https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/atmospherics/temperature_comp.py), [openconcept/utilities/math/integrals.py · multistep_integrator (partials=True)](https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/utilities/math/integrals.py)
- 학습에 쓰는 법: 미분 가능 시뮬 기반 정책 최적화에서 FD 대신 해석·희소 Jacobian으로 기울기 비용 절감
- 함정: 손 미분은 check_partials 같은 검사 없이 틀리기 쉬움

