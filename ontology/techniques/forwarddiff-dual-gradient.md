# ForwardDiff 듀얼수 기울기(소수 파라미터) + 유한차분 대안 (`forwarddiff-dual-gradient`)

- 분류: `differentiation`
- 병목: `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [JuliaControl/ControlSystemIdentification.jl](../../analyses/JuliaControl__ControlSystemIdentification.jl.md)

- 근거: [src/pem.jl · newpem (autodiff = AutoForwardDiff())](https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/pem.jl)
- 학습에 쓰는 법: 파라미터 수가 적은 물리 모델 식별은 순방향 AD 가 역방향보다 단순·빠르다.
- 함정: 파라미터가 수백 개를 넘으면 순방향 AD 비용이 파라미터 수에 비례

