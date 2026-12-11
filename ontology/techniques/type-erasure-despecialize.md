# 목적함수 타입을 Any 필드 뒤로 숨겨 솔버·AD 캐시 컴파일을 목적함수마다 다시 하지 않음 (`type-erasure-despecialize`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `recompilation`
- 사용 저장소: 2개

다른 이름: FunctionWrappers 기반 자동 비특수화(AutoSpecializeCallable)로 사용자 함수·파라미터 타입 변경 시 JIT 재컴파일 제거 / 목적함수 타입을 Any 필드 뒤로 숨겨 솔버·AD 캐시 컴파일을 목적함수마다 다시 하지 않음

## 사례

### [SciML/NonlinearSolve.jl](../../analyses/SciML__NonlinearSolve.jl.md)

- 근거: [lib/NonlinearSolveBase/src/autospecialize.jl · AutoSpecializeCallable](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/autospecialize.jl), [lib/NonlinearSolveBase/src/autospecialize.jl · ParameterDespecializationWrapper](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/autospecialize.jl)
- 학습에 쓰는 법: 다양한 잔차 함수·파라미터 조합을 동적으로 생성하는 모델링·최적화 파이프라인에서 첫 실행 컴파일 지연을 크게 줄인다.
- 함정: Enzyme AD와 AD 기반 희소성 탐지는 FunctionWrappers의 llvmcall 경계를 통과하지 못하므로 호출 전 get_raw_f로 래퍼를 반드시 해제해야 함
- 함정: 극소형 핫루프에서는 간접 호출 오버헤드가 생길 수 있어 FullSpecialize 선택이 유리함

```
if is_fw_wrapped(f.f) && (_uses_enzyme_ad(autodiff) || _uses_ad_sparsity_detector(autodiff))
    f = @set f.f = get_raw_f(f.f)
end
```

### [SciML/Optimization.jl](../../analyses/SciML__Optimization.jl.md)

- 근거: [lib/OptimizationBase/src/despecialize.jl · DespecializedFunction](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/despecialize.jl)
- 학습에 쓰는 법: 보상·목적함수를 자주 바꿔 실험할 때 컴파일(재JIT) 시간이 실행 시간보다 크면 타입 소거로 컴파일을 1회로 고정.
- 함정: 호출마다 동적 디스패치 1회 비용, 반환값이 eltype(x)가 아니면 오류(타입 단언으로 추론 유지)
- 함정: FunctionWrapper는 인자 변환으로 뷰·듀얼 타입 in-place 쓰기를 깨뜨려 쓰지 않는다

```
# the functions (and, for AutoDespecialize, p) are hidden behind a field of type Any
# so the AD preparations and solver caches have the same types for
# every objective, at the cost of one dynamic dispatch per call.
```

