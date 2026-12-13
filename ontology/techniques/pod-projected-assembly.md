# Accumulate phi^T A directly by row-block batches in a POD basis (no full A stored), solve reduced phi^T A phi, recover mu=phi mu_r (`pod-projected-assembly`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Accumulate φᵀA directly in row-block batches with a POD basis (no full A stored), solve the reduced φᵀAφ system, then recover μ=φμ_r

## Cases

### [LSDOlab/VortexAD](../../analyses/LSDOlab__VortexAD.md)

- Evidence: [VortexAD/core/pm/source_doublet/mu_sigma_solver.py · compute_batched_aic_POD_new (phi_T_AIC_batch_func, compute_phi_T_aic_mat_mat) / mu_sigma_solver ROM branch (csdl.solve_linear(AIC_red, RHS_red))](https://github.com/LSDOlab/VortexAD/blob/f8df3414b06a54c5f3f1bdb7c43333636015d964/VortexAD/core/pm/source_doublet/mu_sigma_solver.py)
- Use in training: Project repeatedly solved large linear systems onto an offline basis and solve only the small system. Do the projection blockwise without storing the original matrix.
- Pitfalls: batch_size of phi_T_AIC_batch_func is hardcoded to 2 (argument ignored)
- Pitfalls: experimental leftovers like 'OLD, DOESN'T WORK?' remain in comments

