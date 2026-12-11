# 전체 우변/전체 질량행렬/최소 질량행렬 세 형태 자동 판별, 수치 solve 는 numpy/scipy/사용자 함수 (`mass-matrix-form-selection`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개

## 사례

### [pydy/pydy](../../analyses/pydy__pydy.md)

- 근거: [pydy/codegen/ode_function_generators.py · ODEFunctionGenerator._deduce_system_type ('full rhs' | 'full mass matrix' | 'min mass matrix')](https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/pydy/codegen/ode_function_generators.py)
- 학습에 쓰는 법: 운동학 방정식이 단순하면 최소 질량행렬 형태로 선형계 크기를 줄인다.

