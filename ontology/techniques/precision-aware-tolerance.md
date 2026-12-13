# Tolerance and stagnation checks accounting for the residual floor of float32 iterates (`precision-aware-tolerance`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`, `numerical-drift`
- Repositories: 1

Also known as: Tolerance and stagnation checks that account for the residual floor of float32 iterative solves

## Cases

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- Evidence: [src/warp_wrapper/core/jax_amg_solver.py · config tolerance 1e-6(f64) / 5e-6 / 2e-4(mixed), component-wise tolerance](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/jax_amg_solver.py)
- Use in training: For inner solves in mixed-precision sims, set tolerance to the achievable residual floor per precision and judge per component by per-axis load share.
- Pitfalls: Demanding f64 tolerance in f32 spins until the iteration limit (comment: depth-6 cube 11x short at 1000 iterations)

```
# How far above the tolerance a stalled residual sits.  A Krylov method in
# float32 cannot push the residual below roughly the condition number times the ...
```

