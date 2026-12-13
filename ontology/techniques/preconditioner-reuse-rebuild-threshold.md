# Reuse the AMG hierarchy and rebuild when iteration count exceeds a threshold (`preconditioner-reuse-rebuild-threshold`)

- Category: `warm-start-continuation`
- Bottleneck: `algorithmic-complexity`, `iteration-count`
- Repositories: 1

## Cases

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- Evidence: [src/warp_wrapper/core/jax_amg_solver.py · REBUILD_THRESHOLD = 500](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/jax_amg_solver.py), [src/warp_wrapper/core/amgx_solver.py · _amgx_solvers singleton pool (block_dim, config_type)](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/amgx_solver.py)
- Use in training: In sims where the matrix changes slightly per Newton/time step, don't redo preconditioner setup every time; measure staleness by iteration count and rebuild only when needed.

```
# A reused hierarchy that needs this many Krylov iterations has drifted too far
# from the current tangent.  Rebuild before the following solve.
REBUILD_THRESHOLD = 500
```

