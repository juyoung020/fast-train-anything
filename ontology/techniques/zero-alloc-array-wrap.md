# 1차원 상태 벡터를 정적 크기 PtrArray 로 무할당 재해석 (`zero-alloc-array-wrap`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [src/solvers/dg.jl · wrap_array](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dg.jl)
- 학습에 쓰는 법: 적분기·옵티마이저가 보는 평탄 벡터와 커널이 보는 다차원 배열을 복사 없이 같은 메모리로
- 함정: GC.@preserve 없이 쓰면 세그폴트, AD(Dual) 와는 호환 안 돼 일반 Array 로 폴백

```
PtrArray(pointer(u_ode),
         (StaticInt(nvariables(equations)),
          ntuple(_ -> StaticInt(nnodes(dg)), ndims(mesh))...,
          nelements(dg, cache)))
```

