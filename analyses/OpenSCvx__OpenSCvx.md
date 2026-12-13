# OpenSCvx/OpenSCvx

## Overview
Sequential convexification (SCvx, PTR) trajectory optimization. Symbolic expressions (State/Control/Expr) → augmentation (time, CTCS, time dilation) → unified vector → lowered to JAX functions, and the convex subproblems are solved with qpax, CVXPY (+CVXPYGen) and ICORE (JAX/C/C++).

## Speed claims
No published numbers.

## Techniques
1. **Node-axis vmap + problem-axis vmap** (`linearize_discretize.py::get_solver`): A and B for all nodes at once with `jax.vmap(jax.jacfwd(f))`. Several initial conditions solved simultaneously with `jax.vmap(problem.solve_jax)`.
2. **Whole-SCP while_loop jit** (`Problem.solve_jax`): `lax.while_loop` instead of a Python iteration. The cost: no recording, no output, no time_limit, and grad is unverified.
3. **AOT export cache** (`openscvx/utils/caching.py`): symbolic AST structure hash + dt + BYOF bytecode sha256 → `compiled_*_<hash>.jax`. `jax.export` has no outer vmap rule, so `solve_batched` inserts vmap before export. Applicable to shortening the startup time of training workers.
4. **Graph-coloring sparse Jacobian** (`sparse_jacobian.py::color_columns`): as many JVPs as colors.
5. **Sparse variational ODE** (`linearize_discretize_sparse.py`): ODE dimension `n_x + n_x² + 2 n_x n_u` → `n_x + nnz`.
6. **Automatic trust-region adjustment by acceptance ratio** (`autotuner/acceptance_ratio.py`): γ1=2, γ2=0.5, η=(1e-2,1e-1,0.8), λ_prox∈[1e-3,1e4], convergence ep_tr=1e-4, ep_vc=1e-8.

## Verification and measurement
`tests/e2e/test_brachistochrone.py` (analytic-solution problems), `tests/e2e/test_solve_batched_export_roundtrip.py` (export round-trip equivalence).

## Anti-patterns
- The qpax backend cannot warm start; the documentation itself admits the performance gap.
- The coloring algorithm is Python O(n²m) (one-time).

## Sources
- https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/docs/UnderTheHood/batching_jit_grad.md
- https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/discretization/linearize_discretize.py
- https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/discretization/linearize_discretize_sparse.py
- https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/discretization/sparse_utils/sparse_jacobian.py
- https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/utils/caching.py
- https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/algorithms/autotuner/adaptive_proximal_weight.py
