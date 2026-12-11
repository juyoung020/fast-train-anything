# 목적함수·도함수를 Reactant(XLA)로 추적 컴파일하고 서명별 thunk 캐시 (`compiled-objective-reactant`)

- 분류: `jit-compilation`
- 병목: `launch-overhead`, `pcie-transfer`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SciML/Optimization.jl](../../analyses/SciML__Optimization.jl.md)

- 근거: [lib/OptimizationReactant/src/OptimizationReactant.jl · CompiledCall](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationReactant/src/OptimizationReactant.jl)
- 학습에 쓰는 법: jax.jit과 같은 원리로 손실+기울기를 한 프로그램으로 컴파일하고 데이터는 장치에 상주.
- 함정: 호스트 Array를 넘기면 매 호출 호스트→장치 복사, u0/p를 미리 to_rarray로 장치에 둘 것
- 함정: 스칼라 파라미터를 상수로 굽지 않게 AbstractFloat 추적(track_numbers)
- 함정: 2차 도함수는 폭 1 forward-over-reverse HVP로 밀집 조립

```
thunk = get!(c.thunks, map(typeof, rargs)) do
    return GPUArraysCore.allowscalar(() -> Reactant.compile(c.f, rargs))
end
```

