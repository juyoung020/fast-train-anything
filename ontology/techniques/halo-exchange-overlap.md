# Halo exchange + communication hiding (`halo-exchange-overlap`)

- Category: `multi-device`
- Bottleneck: `communication`, `memory-capacity`
- Repositories: 2

Also known as: @hide_communication - compute and communicate the boundary-width region first, with the interior computed concurrently on another stream / Slab partition on the first index + 2-row halo exchange via lax.ppermute inside shard_map

## Cases

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- Evidence: [src/jaxrans/numerics/slabs.py · slab_stencil](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/numerics/slabs.py)
- Effect: claim: M6 1.08M on 4×V100 1.8x, memory 1/4 per card; source: CHANGELOG.md; conditions: V100 32GB
- Use in training: When a single environment exceeds GPU memory, use spatial slab partitioning + halos.
- Pitfalls: No explicit communication-hiding implementation confirmed — the rest of the step is left to XLA partitioning (CHANGELOG).

### [omlins/ParallelStencil.jl](../../analyses/omlins__ParallelStencil.jl.md)

- Evidence: [src/ParallelKernel/hide_communication.jl · @hide_communication boundary_width block / ranges_outer ranges_inner](https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/ParallelKernel/hide_communication.jl)
- Effect: claim: Nearly ideal weak scaling up to 1024 GPUs on Piz Daint; source: docs/src/overview.md; conditions: 3-D poro-hydro-mechanical
- Use in training: In multi-GPU environment partitioning, compute only the boundary first to start communication and hide latency with the interior computation.
- Pitfalls: Using array broadcast syntax inside the block runs on the default stream and breaks the overlap (docs).
- Pitfalls: computation_calls>1 gives wrong results if the boundary computation depends on interior points.

