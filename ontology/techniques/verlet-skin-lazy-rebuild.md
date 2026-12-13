# Build neighbor lists with cutoff + skin (dr_threshold); rebuild via lax.cond only when max displacement exceeds skin/2 (`verlet-skin-lazy-rebuild`)

- Category: `divergence`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Build neighbors with cutoff plus skin (dr_threshold), rebuild via lax.cond only when max displacement exceeds skin/2

## Cases

### [jax-md/jax-md](../../analyses/jax-md__jax-md.md)

- Evidence: [jax_md/partition.py · neighbor_list_fn (rebuild = jnp.any(dR_sq > threshold_sq))](https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/partition.py)
- Use in training: Run expensive searches (near pairs, collision candidates) only when needed, not every step
- Pitfalls: Under vmap lax.cond computes both branches (select), losing the gain (estimated)
- Pitfalls: On box deformation, threshold corrected by SVD minimum stretch

```
cutoff = r_cutoff + dr_threshold
threshold_sq = (dr_threshold / f32(2)) ** 2
rebuild = jnp.any(dR_sq > threshold_sq)
return lax.cond(rebuild, (position, nbrs.error), partial(neighbor_fn, ...), nbrs, lambda x: x)
```

