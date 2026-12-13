# Separate compiled work for continuous internal stages (0-arg) and discrete boundaries (tick arg) to remove hot-path branches (`two-arity-zoh-walk`)

- Category: `divergence`
- Bottleneck: `branch-divergence`, `instruction-throughput`
- Repositories: 1

Also known as: Split compiled walks for continuous inner stages (0-arg) and discrete boundaries (tick arg) to remove hot-path branches

## Cases

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- Evidence: [src/executor.jl · Gated](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl), [src/executor.jl · run_at!](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl), [src/executor.jl · Establish](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl)
- Use in training: In multi-rate physics-control sims, let RK inner substeps skip the low-rate discrete controller gate check entirely.
- Pitfalls: Putting a sentinel integer for the init special path adds a hot-path branch, so dispatch must be split via a separate marker type (Establish)

```
@inline run_at!(entry, store, xbuf, ẋbuf, cursor, tick) = run_entry!(entry, store, xbuf, ẋbuf, cursor)
@inline function run_at!(entry::Gated, store, xbuf, ẋbuf, cursor, tick::Int)
    (tick - entry.Φ) % entry.D == 0 && run_entry!(entry.entry, store, xbuf, ẋbuf, cursor)
    nothing
end
```

