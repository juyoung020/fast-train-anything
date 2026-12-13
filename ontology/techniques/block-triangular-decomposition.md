# Dulmage-Mendelsohn block triangularization splits equation systems into strongly connected components solved sequentially from small blocks (`block-triangular-decomposition`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `ill-conditioning`
- Repositories: 1

Also known as: Split an equation system into strongly connected components with Dulmage-Mendelsohn and block triangularization and solve sequentially from the smallest block

## Cases

### [Pyomo/pyomo](../../analyses/Pyomo__pyomo.md)

- Evidence: [pyomo/contrib/incidence_analysis/scc_solver.py · generate_strongly_connected_components / solve_strongly_connected_components](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/contrib/incidence_analysis/scc_solver.py), [pyomo/contrib/incidence_analysis/triangularize.py · block_triangularize](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/contrib/incidence_analysis/triangularize.py)
- Use in training: Split large nonlinear algebraic systems (initialization, steady-state computation) into blocks to reduce Newton size

