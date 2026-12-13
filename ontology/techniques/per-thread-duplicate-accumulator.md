# Write per-point counter arrays instead of a shared counter in the parallel loop, sum serially afterward (no contention or atomics) (`per-thread-duplicate-accumulator`)

- Category: `cpu-parallel`
- Bottleneck: `correctness-risk`, `load-imbalance`, `lock-contention`
- Repositories: 2

Also known as: Accumulate into per-thread du replicas then sum (scatter without atomics) / Write to per-point counter arrays instead of a shared counter in parallel loops and sum serially afterwards (no contention or atomics)

## Cases

### [SciML/FiniteVolumeMethod.jl](../../analyses/SciML__FiniteVolumeMethod.jl.md)

- Evidence: [src/equations/main_equations.jl · parallel_fvm_eqs! / combine_duplicated_du!](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/equations/main_equations.jl), [src/solve.jl · get_multithreading_parameters](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/solve.jl), [src/equations/triangle_contributions.jl · get_parallel_triangle_contributions!](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/equations/triangle_contributions.jl)
- Use in training: When several elements contribute to the same state (scatter) in CPU parallel environments, avoid races and atomics with per-thread buffers + a final sum.
- Pitfalls: Memory n x thread count, summation stage is serial
- Pitfalls: Must be wrapped in DiffCache (PreallocationTools) to reuse buffers even when computing the Jacobian with ForwardDiff Dual

```
duplicated_du = DiffCache(similar(u, length(u), nt))
chunked_solid_triangles = [(range, i) for (i, range) in enumerate(index_chunks(solid_triangles; n = nt))]
Threads.@threads for (triangle_range, chunk_idx) in chunked_solid_triangles
...
for _du in eachcol(duplicated_du); du .+= _du; end
```

### [camUrban/PteraSoftware](../../analyses/camUrban__PteraSoftware.md)

- Evidence: [pterasoftware/_aerodynamics_functions.py · collapsed_velocities_from_line_vortices_kernel (point_singularity_counts)](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_aerodynamics_functions.py)
- Use in training: In parallel env steps, write stats (collision counts, etc.) to per-env slots and sum later.

```
# Use per point singularity counts to avoid write races in the parallel loop.
point_singularity_counts = np.zeros((num_points, 3), dtype=np.int64)
for point_id in prange(num_points):
...
# Aggregate per point singularity counts into the output array.
```

