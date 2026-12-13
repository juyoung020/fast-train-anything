# Give CPU-heavy, large-buffer-allocating stages a dedicated thread pool to cut shared-pool contention and cross-arena jemalloc page faults (`dedicated-stage-thread-pool`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `memory-capacity`, `thread-oversubscription`
- Repositories: 1

Also known as: Give CPU-heavy, large-buffer-allocating stages a dedicated thread pool to reduce shared-pool contention and page faults across jemalloc arenas

## Cases

### [facebookresearch/spdl](../../analyses/facebookresearch__spdl.md)

- Evidence: [docs/source/optimization_techniques/dedicated_stage_threads.rst · Examples from production pipelines](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_techniques/dedicated_stage_threads.rst), [docs/source/optimization_techniques/jemalloc.rst · Thread pools and arenas](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_techniques/jemalloc.rst)
- Effect: claim: Loader A epoch 9.6% shorter, transform minor faults/row 152.5→90.3, loader B peak anonymous memory 751→583 GiB; source: docs/source/optimization_techniques/dedicated_stage_threads.rst; conditions: Production pipeline with other optimizations applied
- Use in training: Run the collate stage that builds large batch buffers repeatedly on the same thread to reuse memory
- Pitfalls: Lightweight stages (split, merge, I/O wait) gain nothing from a dedicated pool
- Pitfalls: jemalloc sends allocations over 8MiB to a dedicated arena that returns memory immediately, so reuse always page-faults

