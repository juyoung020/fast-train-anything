# Resolve port/state schema and type conformance checks at @generated codegen time for zero cost on the normal path (`compile-time-conformance-check`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `instruction-throughput`
- Repositories: 1

## Cases

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- Evidence: [src/store.jl · scatter_group!](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/store.jl), [src/executor.jl · _store_successor!](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl), [src/executor.jl · _merge_modes!](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl)
- Use in training: Validate training env state/observation schema contracts at compile time without runtime branches, leaving only pure memory stores on the normal path.
- Pitfalls: Type-unstable user code falls back to runtime dispatch, so checks may repeat on every call

```
@generated function scatter_group!(store, addrs::NamedTuple{Ns}, y::NamedTuple{Ys}, ::Type{T}, ...) where {Ns,Ys,T}
    Set(Ys) == Set(Ns) || return :(throw(DiagnosticError(...)))
    ...
end
```

