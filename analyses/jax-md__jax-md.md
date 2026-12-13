# jax-md/jax-md — differentiable molecular dynamics (JAX)

## Overview
A textbook of how to do dynamic neighbor search on XLA (static shapes). Energy function → forces with `jax.grad`. Common to CPU/GPU/TPU.

## Speed claims
No numbers in the README.

## Techniques
### 1. Fixed buffers with a capacity multiplier + overflow bit (fixed-capacity-buffers)
`neighbor_list(..., capacity_multiplier=1.25)` → `max_occupancy = int(occupancy*1.25 + extra)`. On overflow, `did_buffer_overflow` is raised and execution continues; the user checks outside jit and reallocates with `allocate` (= recompilation).

### 2. Skin-based lazy rebuild (verlet-skin-lazy-rebuild)
```python
cutoff = r_cutoff + dr_threshold
threshold_sq = (dr_threshold / 2) ** 2
rebuild = jnp.any(dR_sq > threshold_sq)
return lax.cond(rebuild, ..., partial(neighbor_fn, max_occupancy=nbrs.max_occupancy), nbrs, lambda x: x)
```
When the box deforms, the threshold is corrected by the minimum stretch from an SVD.

### 3. Cell list (cell-list-binning)
Cell size ≥ cutoff, used only when cells are smaller than box/3 (otherwise the full candidate list is cheaper).

### 4. Neighbor formats (neighbor-format-dense-sparse)
Dense `[N, max]` / Sparse pairs / OrderedSparse (only i<j, half by symmetry).

### 5. TPU: grid convolution (grid-conv-for-irregular-tpu)
`tpu.py`: particles are put into voxel cells (per-cell offset + ID), and neighbor displacement is done with convolution (or separable convolution: less memory, more compute). A particle moves to another cell when its offset exceeds half a cell.

## Use in training
Contact and proximity interactions in JAX environments: fixed capacity + overflow bit + skin rebuild. Note that under a vmap batch lax.cond becomes select (estimated).

## Sources
- https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/partition.py
- https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/tpu.py
- https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/quantity.py
