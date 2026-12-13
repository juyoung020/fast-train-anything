# Preallocate per-thread scratch buffers (maxthreadid of them) (`per-thread-scratch-buffers`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`
- Repositories: 1

Also known as: Preallocate per-thread work buffers (maxthreadid of them)

## Cases

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [src/solvers/dgsem_tree/dg_2d.jl · create_f_threaded / create_cache_mortar (MArray per thread)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_tree/dg_2d.jl)
- Use in training: Remove temporary array allocation inside parallel loops

