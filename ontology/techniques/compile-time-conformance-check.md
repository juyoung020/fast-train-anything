# 포트·상태 스키마 및 타입 적합성 검사를 @generated 코드 생성 시점에 결정해 정상 경로 비용 0화 (`compile-time-conformance-check`)

- 분류: `verification`
- 병목: `correctness-risk`, `instruction-throughput`
- 사용 저장소: 1개

## 사례

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- 근거: [src/store.jl · scatter_group!](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/store.jl), [src/executor.jl · _store_successor!](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl), [src/executor.jl · _merge_modes!](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl)
- 학습에 쓰는 법: 학습 환경의 상태·관측 스키마 계약을 런타임 분기 없이 컴파일 시점에 검증하고, 정상 경로에는 순수 메모리 저장 코드만 남긴다.
- 함정: 타입이 불안정한 사용자 코드는 런타임 디스패치로 떨어져 검사가 매 호출 반복될 수 있음

```
@generated function scatter_group!(store, addrs::NamedTuple{Ns}, y::NamedTuple{Ys}, ::Type{T}, ...) where {Ns,Ys,T}
    Set(Ys) == Set(Ns) || return :(throw(DiagnosticError(...)))
    ...
end
```

