# Octree geometric multigrid PCG (Chebyshev-block Jacobi smoothing) (`geometric-multigrid-preconditioner`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `iteration-count`
- Repositories: 1

Also known as: Octree geometric multigrid (Chebyshev / block-Jacobi smoothing) PCG

## Cases

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- Evidence: [src/warp_wrapper/core/gmg.py · GMGHierarchy, GMGHierarchy.update_values](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/gmg.py)
- Effect: claim: 2-10x per Newton iteration vs AMGX; source: https://github.com/LuoXueling/MechFoundry/pull/4; conditions: RTX A6000, octree mesh
- Use in training: For linear solves inside PDE-based env steps (fluid, structure), use geometry-aware multigrid so iteration count is independent of mesh size.
- Pitfalls: Weak-level skipping is off by default because iteration count grows with depth on boxes with graded boundaries
- Pitfalls: In float32 the fine matrix is symmetric only to rounding level, so a flexible CG (fcg) safeguard is provided

```
A_c = R A P ... bsr_mm run once in "compact" mode to find the patterns (the symbolic
phase); every later update_values reruns them in "masked" mode on the stored patterns,
which is a pure gather with no sort and no atomics.
```

