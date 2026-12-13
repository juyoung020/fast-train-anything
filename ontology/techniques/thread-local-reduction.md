# Auto-convert global atomic reductions (add/max/min) inside offload into thread-local buffer accumulation + one atomic per thread (`thread-local-reduction`)

- Category: `kernel-structure`
- Bottleneck: `instruction-throughput`, `memory-bandwidth`
- Repositories: 1

Also known as: Automatically convert global atomic reductions (add/max/min) inside an offload to thread-local buffer accumulation followed by one atomic per thread

## Cases

### [taichi-dev/taichi](../../analyses/taichi-dev__taichi.md)

- Evidence: [taichi/transforms/make_thread_local.cpp · find_global_reduction_destinations](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/make_thread_local.cpp)
- Use in training: For global sums such as reward sums and statistics, thread-local accumulation -> warp reduction -> one atomic
- Pitfalls: Not applied if plain loads/stores are mixed on the same destination (conservative maybe_same_address analysis)

```
// Find the destinations of global atomic reductions that can be demoted into TLS buffer.
// Excluded if the same address has another load/store or a different kind of atomic operation
```

