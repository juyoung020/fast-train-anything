# 선형계를 암시적 컴포넌트로 두고 adjoint 로 미분 (`implicit-adjoint-component`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/OpenAeroStruct](../../analyses/mdolab__OpenAeroStruct.md)

- 근거: [openaerostruct/aerodynamics/solve_matrix.py · SolveMatrix(om.ImplicitComponent).apply_nonlinear (R = A·Γ - rhs)](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/aerodynamics/solve_matrix.py)
- 학습에 쓰는 법: 풀이 반복을 펼쳐 역전파하지 말고 잔차 R(x,u)=0 의 해석적 편미분과 adjoint 로 설계변수 수와 무관한 비용의 기울기를 얻는다.

