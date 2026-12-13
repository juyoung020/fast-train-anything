# With fixed geometry compute the influence matrix (AIC) once across conditions; only the RHS matvec per condition (`hoist-geometry-invariant-aic`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: With fixed geometry, compute the influence coefficient matrix (AIC) once along the condition axis and only do the RHS matvec per condition

## Cases

### [LSDOlab/VortexAD](../../analyses/LSDOlab__VortexAD.md)

- Evidence: [VortexAD/core/pm/source_doublet/mu_sigma_solver.py · mu_sigma_solver (constant_geometry → reuses AIC_sigma[0,:,:] in the loop) / compute_batched_aic_POD_new (num_nodes_geom = 1)](https://github.com/LSDOlab/VortexAD/blob/f8df3414b06a54c5f3f1bdb7c43333636015d964/VortexAD/core/pm/source_doublet/mu_sigma_solver.py)
- Use in training: In batched sims compute invariant matrices shared across envs (geometry, inertia) once without a batch axis.
- Pitfalls: without constant_geometry the AIC is (num_nodes, N, N), so memory scales with condition count

