# Headline = complete cases / campaign wall clock; timer starts before preprocessing and H2D and includes normalization, features, all chunks, inverse transform, result return to host, and sync (`complete-case-throughput-protocol`)

- Category: `measurement`
- Bottleneck: `measurement-error`, `postprocessing-cost`, `preprocessing-cost`
- Repositories: 1

Also known as: Headline = complete cases / campaign wall clock; timer starts before preprocessing and H2D and covers normalization, features, all chunks, inverse transform, host return of results and sync

## Cases

### [FluidsBench/fluidsbench-submission](../../analyses/FluidsBench__fluidsbench-submission.md)

- Evidence: [METHODOLOGY.md · timing_protocol=fluidsbench-complete-case-v1](https://github.com/FluidsBench/fluidsbench-submission/blob/b5c75604fdb9ad8bf0654dba8c28e146ef3d62af/METHODOLOGY.md)
- Use in training: When measuring training/inference throughput, keep pre/postprocessing inside the boundary to see the real bottleneck and avoid the kernel-only-fast illusion.
- Pitfalls: do not skip work by caching model-specific preprocessing between repeats
- Pitfalls: query batches, partial meshes and surface-only results are different work from complete results — never compare mixed

```
3. Start the campaign timer with the benchmark's unprocessed case inputs in host
   memory, before any model-specific preprocessing or host-to-device transfer.
   Include normalization, features, every chunk/forward pass, inverse transforms,
   mapping to the required benchmark support, and transfer of the complete
   predictions back to host memory. Synchronize accelerators before stopping.
```

