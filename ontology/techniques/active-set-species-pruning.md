# Remove trace species with mole fraction below threshold (-log tolMoles) during iteration to shrink the matrix (`active-set-species-pruning`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `ill-conditioning`
- Repositories: 1

Also known as: Remove trace species whose mole fraction falls below a threshold (-log tolMoles) from the system during iteration to shrink the matrix

## Cases

### [CombustionToolbox/combustion_toolbox](../../analyses/CombustionToolbox__combustion_toolbox.md)

- Evidence: [+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumGibbs.m · obj.updateTemp, removeElements, filterSpeciesTemperatureRange](https://github.com/CombustionToolbox/combustion_toolbox/blob/fe1c1c68db50fbd5788c0d860366ce9357889685/+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumGibbs.m)
- Use in training: Shrink inner solves with an active-set approach keeping only active contacts/constraints
- Pitfalls: Removed species may be needed again, so condensed-phase and ion checks are separate steps

```
SIZE = -log(obj.tolMoles);
[index, indexCondensed, indexGas, indexIons, NG, NS, N] = obj.updateTemp(N, index, ...);
```

