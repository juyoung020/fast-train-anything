# Traverse schedule entries as reference-holding chunk tuples + @noinline barriers + @generated unrolling (`chunked-unrolled-tuple-walk`)

- Category: `jit-compilation`
- Bottleneck: `launch-overhead`, `memory-bandwidth`, `recompilation`
- Repositories: 1

Also known as: Walk schedule entries via reference-holding chunk tuples + @noinline barriers + @generated unrolling

## Cases

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- Evidence: [src/executor.jl · Chunk](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl), [src/executor.jl · _walk](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl), [src/store.jl · _unrolled](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/store.jl)
- Effect: claim: 100 feedback loops (300 components) at 1.6 us/step, 0-byte allocation, inference holds even at 120 chunks; source: design/reports/20261210_pathsim_comparison/report.md; conditions: Apple M4, Julia 1.13.4, RK4
- Use in training: In simulators wiring many heterogeneous modules (sensors, controllers, plants), avoid both dynamic dispatch and giant single-function compile blowups.
- Pitfalls: Base.tail recursion breaks inference beyond 32-element tuples, causing heap allocation per call, so @generated bulk unrolling is required
- Pitfalls: An immutable Chunk struct gets copied inline at every @noinline call, so use a mutable struct to pass a single pointer

```
mutable struct Chunk{E<:Tuple,S,X}
    entries::E; store::S; xbuf::X; ẋbuf::X; cursor::ExecutionCursor
end
@noinline (chunk::Chunk)() = _walk(chunk.entries, chunk.store, chunk.xbuf, chunk.ẋbuf, chunk.cursor)
_unrolled(statement, n::Int) = Expr(:block, Expr(:meta, :inline), map(statement, 1:n)..., :nothing)
```

