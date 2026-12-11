# DifferentiationInterface prepare_* 로 AD 준비물·작업 버퍼 1회 생성 후 재사용 (`ad-preparation-reuse`)

- 분류: `memory-layout`
- 병목: `algorithmic-complexity`, `memory-capacity`, `python-overhead`
- 사용 저장소: 2개

다른 이름: AD 준비물(prepare_gradient/jacobian/hessian)을 한 번 만들어 모든 평가에 재사용 / DifferentiationInterface prepare_* 로 AD 준비물·작업 버퍼 1회 생성 후 재사용

## 사례

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- 근거: [src/controller/nonlinmpc.jl · prepare_gradient / prepare_jacobian / Cache(...)](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/controller/nonlinmpc.jl)
- 학습에 쓰는 법: 매 제어 주기 같은 크기 문제를 미분할 때 테이프·색칠·버퍼를 생성 시 한 번만 만든다.
- 함정: Cache 인자는 듀얼수 타입으로도 쓸 수 있게 DI 가 관리 - 직접 전역 버퍼를 쓰면 AD 타입 불일치

```
J_cache = (Cache(ΔŨ), Cache(x̂0end), Cache(Ue), Cache(Ŷe), ...)
∇J_prep = prepare_gradient(J!, mpc.gradient, mpc.Z̃, J_cache...)
```

### [SciML/Optimization.jl](../../analyses/SciML__Optimization.jl.md)

- 근거: [lib/OptimizationBase/src/OptimizationDIExt.jl · instantiate_function](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/OptimizationDIExt.jl), [lib/OptimizationBase/src/OptimizationDISparseExt.jl · _instantiate_function](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/OptimizationDISparseExt.jl)
- 학습에 쓰는 법: 학습 루프에서 미분 함수의 테이프·작업 버퍼·색칠 결과를 루프 밖에서 한 번 준비하고 스텝마다 재사용.
- 함정: 준비물은 입력 타입에 묶인다: _prep_valid(Tx0, θ)가 거짓이면(타입 바뀜) 준비 없는 느린 경로로 떨어진다
- 함정: 사용자가 준 f.grad가 있으면 AD fg!를 따로 만들지 않는다(주석에 이유 명시)

```
prep_grad = prepare_gradient(f.f, adtype.dense_ad, x, Constant(p))
function grad(res, θ)
    return gradient!(f.f, res, prep_grad, adtype.dense_ad, θ, Constant(p))
end
```

