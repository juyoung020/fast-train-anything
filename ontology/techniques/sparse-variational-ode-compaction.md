# Integrate only structurally nonzero entries of STM Φ, B_d, C_d in the variational equations (`sparse-variational-ode-compaction`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `memory-bandwidth`
- Repositories: 1

Also known as: Integrate by putting only the structural nonzero elements of the state transition matrices Φ, B_d and C_d into the variational equations

## Cases

### [OpenSCvx/OpenSCvx](../../analyses/OpenSCvx__OpenSCvx.md)

- Evidence: [openscvx/discretization/linearize_discretize_sparse.py · LinearizeDiscretizeSparse.get_solver](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/discretization/linearize_discretize_sparse.py), [openscvx/discretization/linearize_discretize.py · _dVdt / _calculate_discretization](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/discretization/linearize_discretize.py)
- Use in training: In multiple-shooting linearization (per-segment A,B discretization), reduce the augmented ODE dimension to nnz to cut integration cost
- Pitfalls: Falls back to the dense path if there is no pattern or it is fully dense

```
# reduces the ODE system dimension from n_x + n_x² + 2·n_x·n_u
# to n_x + nnz_Ad + nnz_Bd + nnz_Cd per segment.
```

