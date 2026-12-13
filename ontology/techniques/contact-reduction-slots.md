# Reduce thousands of mesh-pair contacts to a representative subset via (normal bin × 2D extreme direction) + per-bin max depth + per-voxel max depth slots (`contact-reduction-slots`)

- Category: `contact-collision`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Keep only a representative subset of the thousands of contacts of a mesh pair as (normal bin x 2D extreme direction) + per-bin max depth + per-voxel max depth slots

## Cases

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- Evidence: [newton/_src/geometry/contact_reduction.py · module docstring (Spatial Extreme Slots / Per-Bin Max-Depth / Voxel-Based Depth)](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/newton/_src/geometry/contact_reduction.py), [newton/_src/geometry/contact_reduction_global.py · GlobalContactReducer](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/newton/_src/geometry/contact_reduction_global.py)
- Use in training: In manipulation tasks with many mesh contacts, bound solver row count and memory by an upper limit
- Pitfalls: CI verifies only the dodecahedron, other polyhedra are experimental
- Pitfalls: Contacts near bin boundaries change group when the normal moves (no memory)

```
NORMAL_BINNING_POLYHEDRON = "dodecahedron"
NUM_SPATIAL_DIRECTIONS = 6
# constants are baked into the kernel with wp.static() - zero runtime overhead, changing them needs a restart
```

