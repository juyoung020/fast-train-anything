# 파라미터를 타입별 버퍼(tunable·constant·discrete·caches)로 나눠 저장 (`typed-parameter-buffers`)

- 분류: `memory-layout`
- 병목: `memory-roundtrip`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SciML/ModelingToolkit.jl](../../analyses/SciML__ModelingToolkit.jl.md)

- 근거: [lib/ModelingToolkitBase/src/systems/index_cache.jl · IndexCache / BufferTemplate / ParameterIndex](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/lib/ModelingToolkitBase/src/systems/index_cache.jl), [lib/ModelingToolkitBase/src/systems/parameter_buffer.jl · MTKParameters](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/lib/ModelingToolkitBase/src/systems/parameter_buffer.jl)
- 학습에 쓰는 법: 시스템 식별·파라미터 최적화에서 미분할 파라미터만 연속 벡터로 두어 기울기 계산과 remake 비용을 줄인다.
- 함정: AD·최적화는 tunable 부분만 평탄 벡터로 다룬다(SciMLStructures 포션). 비수치 파라미터가 섞이면 별도 Nonnumeric 버퍼

```
struct BufferTemplate
    type::TypeT
    length::Int
end
```

