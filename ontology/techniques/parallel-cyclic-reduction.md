# Cyclic reduction instead of sequential tridiagonal solve (`parallel-cyclic-reduction`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `low-occupancy`
- Repositories: 1

Also known as: Line-implicit block tridiagonal preconditioner via cyclic reduction instead of Thomas

## Cases

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- Evidence: [src/jaxrans/core/linalg.py · factor_cyclic_reduction / solve_cyclic_reduction](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/core/linalg.py), [src/jaxrans/solvers/preconditioners.py · line_implicit_j](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/preconditioners.py)
- Effect: claim: Newton step 136 → 21.5 ms (RAE 2822), 186 → 127 ms (M6 135k); source: CHANGELOG.md; conditions: A100, solution identical up to rounding
- Use in training: Parallelize sequential recurrences (tridiagonal, scans) on the GPU with cyclic reduction/associative scan.

