# Skip rebuild on steps with unchanged mesh and topology, reuse setup (`skip-rebuild-when-unchanged`)

- Category: `warm-start-continuation`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Skip rebuild and reuse setup for mesh-invariant, topology-preserving steps

## Cases

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- Evidence: [src/warp_wrapper/core/shape_opt.py · estimated: shape-optimization fast paths (PR #4 description)](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/shape_opt.py)
- Effect: claim: shape optimization 236 -> 89 s, topology optimization 239 -> 92 s (combined with other changes); source: https://github.com/LuoXueling/MechFoundry/pull/4; conditions: RTX A6000
- Use in training: In design loops or curricula where env geometry does not change, reuse mesh, preconditioner, and quadrature-point caches.

