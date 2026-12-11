# 이종 신호 포트를 리프 원소 타입별 연속 배열(CellStore)로 평탄화하고 오프셋을 필드에 저장 (`per-eltype-cell-store`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `python-overhead`, `recompilation`
- 사용 저장소: 1개

## 사례

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- 근거: [src/store.jl · StoreBundle](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/store.jl), [src/store.jl · gather_cell](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/store.jl), [src/store.jl · scatter_cell!](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/store.jl)
- 학습에 쓰는 법: 이종 상태·관측 신호를 힙 박싱 없이 타입별 연속 버퍼로 묶고, 오프셋을 타입 파라미터가 아닌 필드에 두어 같은 타입의 여러 개체가 단일 컴파일 코드를 공유하게 한다.
- 함정: 단일 배열 크기가 512 원소를 넘으면 리프 전개 코드 생성으로 컴파일 비용이 급증함

```
struct CellAddr{P,K}
    offsets::NTuple{K,Int}
end
struct CellStore{T}
    buffer::Vector{T}
end
```

