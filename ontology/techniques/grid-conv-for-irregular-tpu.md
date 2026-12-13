# On TPU, place particles in voxel cells (one per cell, center offset stored) and compute neighbor displacements with (separable) convolutions (`grid-conv-for-irregular-tpu`)

- Category: `algo-selection`
- Bottleneck: `tensor-core-underuse`, `uncoalesced-access`
- Repositories: 1

Also known as: On TPU, place particles in voxel cells (one per cell, storing center offset) and compute neighbor displacements via (separable) convolution

## Cases

### [jax-md/jax-md](../../analyses/jax-md__jax-md.md)

- Evidence: [jax_md/tpu.py · module docstring](https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/tpu.py)
- Use in training: On accelerators with slow gather/scatter (TPU), turn irregular compute into dense convolutions to use the matrix units
- Pitfalls: Neighbors may be lost if a particle cannot follow outside its cell (frustrated)

```
# 1) Particles are stored in pixel / voxel cells ... offset from the center and the ID
# 2) Displacements ... computed using either convolutions or separable convolutions
```

