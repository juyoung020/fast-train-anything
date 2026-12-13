# Cell hash → thrust::sort_by_key → load previous element hash into shared memory to write cellStart/cellEnd at boundaries (`cell-list-binning`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`, `memory-roundtrip`
- Repositories: 2

Also known as: Cell hash computation -> thrust::sort_by_key -> load the previous element's hash into shared memory and write cellStart/cellEnd at boundaries / Hash particles into a uniform grid with cell size ≥ cutoff to limit neighbor candidates to 27 cells; used only when cells are smaller than box/3

## Cases

### [jax-md/jax-md](../../analyses/jax-md__jax-md.md)

- Evidence: [jax_md/partition.py · cell_list](https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/partition.py), [jax_md/partition.py · neighbor_fn (jnp.any(cell_size < _box / 3.0))](https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/partition.py)
- Use in training: Proximity queries for many agents/particles from O(N^2) to O(N)
- Pitfalls: In small boxes O(N^2) all-candidates beats cell lists — chosen automatically

```
indices = jnp.array(jnp.floor(position / cell_size), dtype=i32)
```

### [projectchrono/chrono](../../analyses/projectchrono__chrono.md)

- Evidence: [src/chrono_fsi/sph/physics/SphCollisionSystem.cu · calcHashD / findCellStartEndD](https://github.com/projectchrono/chrono/blob/795dff3cc702996b03ac7bac1fa8042d1eb2c81f/src/chrono_fsi/sph/physics/SphCollisionSystem.cu)
- Use in training: The standard GPU pattern for particle and agent proximity search (hash -> sort -> cell ranges)
- Pitfalls: calcHashD reports NaN and out-of-range cases with printf - good for debugging, but printf inside a hot kernel burdens registers and code size (inferred)

```
extern __shared__ uint sharedHash[];  // blockSize + 1 elements
sharedHash[threadIdx.x + 1] = hash;
if (index > 0 && threadIdx.x == 0) sharedHash[0] = gridMarkerHashD[index - 1];
__syncthreads();
if (index == 0 || hash != sharedHash[threadIdx.x]) { cellStartD[hash] = index; ... }
```

