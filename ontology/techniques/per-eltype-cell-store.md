# Flatten heterogeneous signal ports into contiguous per-leaf-type arrays (CellStore), offsets stored in fields (`per-eltype-cell-store`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `python-overhead`, `recompilation`
- Repositories: 1

Also known as: Flatten heterogeneous signal ports into per-leaf-element-type contiguous arrays (CellStore), storing offsets in fields

## Cases

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- Evidence: [src/store.jl · StoreBundle](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/store.jl), [src/store.jl · gather_cell](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/store.jl), [src/store.jl · scatter_cell!](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/store.jl)
- Use in training: Pack heterogeneous state/observation signals into per-type contiguous buffers without heap boxing, and keep offsets in fields rather than type parameters so many instances of the same type share one compiled code path.
- Pitfalls: When a single array exceeds 512 elements, leaf-unrolled codegen makes compile cost spike

```
struct CellAddr{P,K}
    offsets::NTuple{K,Int}
end
struct CellStore{T}
    buffer::Vector{T}
end
```

