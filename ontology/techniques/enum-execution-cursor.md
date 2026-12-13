# Execution cursor field as value-type Enum/Int instead of reference Symbol: removes atomic store barriers, enables LLVM store merging (`enum-execution-cursor`)

- Category: `memory-layout`
- Bottleneck: `instruction-throughput`, `latency-bound`
- Repositories: 1

Also known as: Keep the execution cursor field as a value-type Enum/Int instead of reference Symbol to remove atomic store barriers and enable LLVM store merging

## Cases

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- Evidence: [src/executor.jl · CursorFn](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl), [src/executor.jl · ExecutionCursor](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl), [src/executor.jl · _clear_dispatch!](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl)
- Use in training: When tracking error locations or recording debug state in sim hot loops without exception frames, overwrite only non-GC integer/enum words.
- Pitfalls: GC reference fields like Symbol trigger ordered atomic stores on ARM etc., blocking adjacent store merging and dead store elimination

```
@enum CursorFn::Int FN_NONE FN_Y_STATE FN_Y_FEEDTHROUGH FN_X_DERIV FN_S_UPDATE FN_GUARD FN_HANDLER FN_X_PROJECTION
@inline function _clear_dispatch!(cursor::ExecutionCursor)
    cursor.comp = 0; cursor.fn = FN_NONE; nothing
end
```

