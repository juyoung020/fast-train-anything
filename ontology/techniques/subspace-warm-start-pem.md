# 부분공간 식별(N4SID) 해를 PEM 비선형 최적화 초기값으로 (`subspace-warm-start-pem`)

- 분류: `warm-start-continuation`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [JuliaControl/ControlSystemIdentification.jl](../../analyses/JuliaControl__ControlSystemIdentification.jl.md)

- 근거: [src/pem.jl · newpem](https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/pem.jl), [src/subspace.jl · n4sid](https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/subspace.jl)
- 학습에 쓰는 법: 학습된 동역학 모델(시스템 ID) 파라미터 최적화를 선형 최소제곱/부분공간 해에서 시작해 국소해·반복을 줄인다.
- 함정: 출력 비선형이 있으면 부분공간 초기값을 못 쓰고 작은 무작위 초기값으로 떨어짐

```
sys0 = output_nonlinearity === nothing ? subspaceid(d, nx; zeroD, focus, stable) :
       0.001*ssrand(d.ny, d.nu, nx, proper=zeroD, Ts=d.Ts),
```

