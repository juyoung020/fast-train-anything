# 목적함수 타입을 Any 필드 뒤로 숨겨 솔버·AD 캐시 컴파일을 목적함수마다 다시 하지 않음 (`type-erasure-despecialize`)

- 분류: `jit-compilation`
- 병목: `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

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

