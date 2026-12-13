# Compute the NxN influence matrix by row blocks (batch_size) via batch_function to cap intermediate tensor memory (`row-batched-dense-assembly`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`
- Repositories: 1

Also known as: Compute the N×N influence coefficients via batch_function in row blocks (batch_size) to cap intermediate tensor memory

## Cases

### [LSDOlab/VortexAD](../../analyses/LSDOlab__VortexAD.md)

- Evidence: [VortexAD/core/pm/source_doublet/mu_sigma_solver.py · unstructured_AIC_computation_UW_looping_mixed (csdl.experimental.batch_function(compute_aic_batched, batch_size=batch_size, batch_dims=[1]*2+[None]*8))](https://github.com/LSDOlab/VortexAD/blob/f8df3414b06a54c5f3f1bdb7c43333636015d964/VortexAD/core/pm/source_doublet/mu_sigma_solver.py)
- Use in training: Compute pairwise interaction (N²) matrices in row blocks to limit GPU/CPU memory peaks.
- Pitfalls: records the graph with a double Python loop per cell-type pair. Many cell types make the graph large

