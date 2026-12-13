# Clone forward fragments of a pipeline stage right before their backward users, recomputing instead of storing activations (optionally merged into consumers) (`rematerialize-to-peak-memory`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`, `memory-capacity`
- Repositories: 2

Also known as: If the total live value size (peak memory) exceeds the limit, recompute values right before use instead of storing them / Replicate a pipeline stage's forward fragment right before the backward user and recompute instead of storing activations (optionally merged into the consuming fragment)

## Cases

### [openxla/shardy](../../analyses/openxla__shardy.md)

- Evidence: [docs/mpmd/mpmd_optimize_passes.md · -mpmd-remat-fragment](https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/docs/mpmd/mpmd_optimize_passes.md)
- Use in training: Reduce microbatch activation memory with recomputation in pipeline parallelism

```
Finds pairs of fragments (forward+backward) that need to be rematerialized
and clones every forward fragment before its backward user
```

### [openxla/xla](../../analyses/openxla__xla.md)

- Evidence: [xla/hlo/transforms/simplifiers/hlo_rematerialization.h · HloRematerialization](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/hlo/transforms/simplifiers/hlo_rematerialization.h)
- Use in training: Automatic recomputation for large-batch training that exceeds the memory limit, together with the jax.checkpoint policy
- Pitfalls: A later CSE merges the recomputation again and erases the effect - it must run right before code generation

```
// HLO pass which rematerializes instructions to reduce peak memory use, where
// memory use is defined as the total size of all live HLO instruction
// values. Parameters and constants are included in memory use estimates.
// CSE will undo the effects of this optimization and should not be run after
```

