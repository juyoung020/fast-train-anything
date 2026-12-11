# AD 준비물(prepare_gradient/jacobian/hessian)을 한 번 만들어 모든 평가에 재사용 (`ad-preparation-reuse`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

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

