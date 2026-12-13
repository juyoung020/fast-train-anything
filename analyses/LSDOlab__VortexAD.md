# LSDOlab/VortexAD

- Commit `f8df3414`, Python/CSDL, LGPL-3.0. Potential-flow panel method and VLM, adjoint automatic differentiation. relevance: partial. No speed claims or benchmarks.
- Techniques:
  - `hoist-geometry-invariant-aic`: if the geometry is fixed, build the AIC only once.
  - `row-batched-dense-assembly`: compute the N² influence coefficients in row blocks with batch_function to limit memory.
  - `pod-projected-assembly`: instead of storing the full A, accumulate φᵀA in blocks and then solve the reduced system.
- Verification: with a unit basis, check that the full-order (FOM) solution is recovered by the ROM (tests/test_ROM_identity_basis.py).
- Anti-pattern: the main solver still has commented-out OLD functions, exit() and print, and the phi_T batch size is hard-coded to 2.
- Source: https://github.com/LSDOlab/VortexAD/blob/f8df3414b06a54c5f3f1bdb7c43333636015d964/VortexAD/core/pm/source_doublet/mu_sigma_solver.py
