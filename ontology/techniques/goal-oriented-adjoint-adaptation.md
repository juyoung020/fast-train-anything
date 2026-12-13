# Adjoint-based goal-oriented mesh adaptation (refine only where output error originates) (`goal-oriented-adjoint-adaptation`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Adjoint-based goal-oriented mesh adaptation (refine only where it contributes to the error of the output of interest)

## Cases

### [nasa/pyrefine](../../analyses/nasa__pyrefine.md)

- Evidence: [pyrefine/refine/goal_oriented.py · RefineGoalOriented](https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/refine/goal_oriented.py), [pyrefine/simulation/fun3d_adjoint.py · SimulationFun3dSFEAdjoint](https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/simulation/fun3d_adjoint.py)
- Use in training: The principle of allocating compute only to regions sensitive to the training objective (reward, loss).
- Pitfalls: Both forward and adjoint analyses must run, so cost per stage increases

