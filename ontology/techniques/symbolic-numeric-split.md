# Symbolic phase (pattern) of sparse products/factorizations once, repeat only the numeric phase (`symbolic-numeric-split`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `memory-roundtrip`
- Repositories: 1

Also known as: Symbolic phase (pattern) of sparse products and factorizations once, repeat only the numeric phase

## Cases

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- Evidence: [src/warp_wrapper/core/gmg.py · bsr_mm compact → masked](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/gmg.py), [src/warp_wrapper/core/condensation.py · extend_bsr_pattern (Called once per mesh topology, cached)](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/condensation.py), [src/warp_wrapper/core/jax_amg_solver.py · module docstring: expands the sparse pattern once per structure](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/jax_amg_solver.py)
- Use in training: In sims with fixed topology, cache sparsity patterns and coarse-operator structure and update values only.

