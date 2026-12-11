# 헤더 전용 전진 모드 이중수 자동미분 (`forward-mode-dual-ad`)

- 분류: `differentiation`
- 병목: `developer-time`
- 사용 저장소: 2개

다른 이름: ForwardDiff 듀얼수 기울기(소수 파라미터) + 유한차분 대안 / 헤더 전용 전진 모드 이중수 자동미분

## 사례

### [JuliaControl/ControlSystemIdentification.jl](../../analyses/JuliaControl__ControlSystemIdentification.jl.md)

- 근거: [src/pem.jl · newpem (autodiff = AutoForwardDiff())](https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/pem.jl)
- 학습에 쓰는 법: 파라미터 수가 적은 물리 모델 식별은 순방향 AD 가 역방향보다 단순·빠르다.
- 함정: 파라미터가 수백 개를 넘으면 순방향 AD 비용이 파라미터 수에 비례

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- 근거: [headeronly/tinyad.hpp · tinyad](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/headeronly/tinyad.hpp)
- 학습에 쓰는 법: 입력 몇 개의 민감도(공탄성 연속법 야코비안)는 이중수로 유한차분 오차 없이.

