# A 를 삼중대각(modal) 형태로 파라미터화해 변수 수 축소 (`tridiagonal-state-parametrization`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `ill-conditioning`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [JuliaControl/ControlSystemIdentification.jl](../../analyses/JuliaControl__ControlSystemIdentification.jl.md)

- 근거: [src/pem.jl · newpem (trivec(A))](https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/pem.jl)
- 학습에 쓰는 법: 선형 상태공간 동역학 학습 시 n^2 대신 3n-2 파라미터로 조건수와 최적화 비용을 낮춘다.
- 함정: 삼중대각 유지 유사변환 방향으로 비식별(H 특이) - 공분산 계산 시 그 방향을 직교 여공간으로 제거(pem_parameter_covariance docstring)

```
T.(zeroD ? [trivec(A); vec(B); vec(C); vec(K); vec(x0i)] : [trivec(A); vec(B); vec(C); vec(D); vec(K); vec(x0i)])
```

