# @noinline input-gathering barrier for field-store-only consumers to stop O(N^3) blowup in compiler escape analysis (`escape-analysis-noinline-barrier`)

- Category: `jit-compilation`
- Bottleneck: `developer-time`, `recompilation`
- Repositories: 1

Also known as: Put a @noinline input-gather barrier on field-store-only consumers to block O(N^3) blowup in compiler escape analysis

## Cases

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- Evidence: [src/store.jl · gather_input_barrier](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/store.jl), [src/executor.jl · make_bundle](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl)
- Effect: claim: avoids 40 s compile blowup for 200-wide gather, runtime cost ~3 ns (0 alloc); source: src/store.jl; conditions: Julia 1.13 escape analysis on field-store-only consumers
- Use in training: In JIT/compiler-based simulators, cut analysis scope at function boundaries when building wide state structs makes compile time jump nonlinearly.
- Pitfalls: Disabling inlining adds ~3 ns call cost, so apply only to store-update/handler paths where compile blowup actually occurs

```
@noinline gather_input_barrier(addrs, store) = gather_input(addrs, store)
```

