# Fixed operation order gives bit-identical parallel decomposition regardless of thread count (`thread-count-invariant-parallelism`)

- Category: `cpu-parallel`
- Bottleneck: `correctness-risk`, `numerical-drift`
- Repositories: 1

Also known as: Fix operation order so the parallel decomposition is bit-identical regardless of thread count

## Cases

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- Evidence: [docs/manual/structural/linear-solvers.md · PANEL / TILE are part of every entry's sequence of operations](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/structural/linear-solvers.md), [crates/solver/tests/speed.rs · timed (bits(r) equality across thread counts)](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/solver/tests/speed.rs)
- Use in training: Do parallel environment resets and reductions in a fixed order so the training curve is bit-reproducible even when the worker count changes.
- Pitfalls: Constants that fix operation order such as PANEL and TILE must be distinguished from constants that only split work (BATCH_BYTES, etc.).

```
let found = bits(&r);
match &first {
    Some(expected) => assert!(*expected == found, "{name}: {count} threads give another result"),
    None => first = Some(found),
}
```

