# Decompose the block graph into acyclic levels (depth) and algebraic loops for single-pass ordered evaluation (`dag-level-scheduling`)

- Category: `integrator-solver`
- Bottleneck: `algorithmic-complexity`, `iteration-count`
- Repositories: 1

Also known as: Decompose the block graph into acyclic levels (depth) and algebraic loops for one ordered evaluation

## Cases

### [pathsim/pathsim](../../analyses/pathsim__pathsim.md)

- Evidence: [src/pathsim/utils/graph.py · Graph._assemble / Graph.depth](https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/utils/graph.py)
- Use in training: Topologically sort the evaluation order of a modular sim (sensor -> control -> plant) in advance to remove per-step iterative convergence.
- Pitfalls: With no loops it ends with one level-ordered evaluation, no fixed-point iteration - whether loops exist governs the cost

```
Analyzes the graph structure to separate acyclic (DAG) and cyclic (loop)
components. Computes depths for all blocks and organizes them into levels
```

