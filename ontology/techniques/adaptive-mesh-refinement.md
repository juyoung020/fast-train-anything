# Adaptive mesh refined only where needed (`adaptive-mesh-refinement`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

## Cases

### [DLR-AMR/t8code](../../analyses/DLR-AMR__t8code.md)

- Evidence: [src/t8_forest/t8_forest_adapt.cxx · t8_forest_adapt / t8_forest_adapt_coarsen_recursive](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_forest/t8_forest_adapt.cxx)
- Effect: claim: Orders-of-magnitude speedup vs uniform fine mesh (qualitative); source: README.md; conditions: local phenomena such as shocks and boundary layers
- Use in training: When adding spatial fields (terrain, obstacle distance fields, flow surrogate fields) to training envs, refine only regions of interest
- Pitfalls: 2:1 balance (t8_forest_balance) and repartitioning cost on every adaptation - too short an adaptation period is a net loss (estimate)

