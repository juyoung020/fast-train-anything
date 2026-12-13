# On GPU, distribute symmetric half pairs evenly across threads via cyclic offsets + shared-memory exchange (`cyclic-half-sweep-gpu`)

- Category: `kernel-structure`
- Bottleneck: `branch-divergence`, `compute-bound`, `load-imbalance`
- Repositories: 1

Also known as: On the GPU, distribute symmetric half-pairs evenly across threads with a cyclic offset + shared-memory exchange

## Cases

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [src/solvers/dgsem_p4est/dg_3d_gpu.jl · flux_differencing_KAkernel!(…, ::HalfSweep, …)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_p4est/dg_3d_gpu.jl)
- Use in training: When splitting within-entity pair computation across warps/blocks, equalize every thread's iteration count with a cyclic offset instead of an i<j triangular loop
- Pitfalls: If the node count is even, an antipodal pair is shared by two threads -> weight 1/2
- Pitfalls: Shared memory 48 KiB (NVIDIA)/64 KiB (AMD), warn if workgroup exceeds 1024 and recommend FullSweepGlobal (check_flux_differencing_shared_memory)

```
KernelAbstractions.Extras.@unroll for offset in 1:half_nnodes
    weight = (even_nodes && offset == half_nnodes) ? 0.5f0 : 1.0f0
    ii = mod(i - 1 + offset, NNODES) + 1
    ...
    flux_local[v, i, j, k] = fluxtilde1[v]
    @synchronize
    iib = mod(i - 1 - offset, NNODES) + 1
    du_local = du_local + (weight*derivative_split[i, ii])*fluxtilde1 +
               (weight*derivative_split[i, iib]) * get_node_vars(flux_local, …, iib, j, k)
```

