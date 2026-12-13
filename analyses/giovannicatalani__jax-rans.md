# giovannicatalani/jax-rans — JAX GPU RANS (relevance: core)

## Overview
A compressible Euler, NS and SA RANS solver written in JAX. It uses structured multiblock 2D/3D grids and runs in FP64 on the GPU (multi-GPU possible). It also provides exact derivatives of converged forces. Its verification system is the most solid in this batch.

## Speed claims
| Item | Value | Source |
|---|---|---|
| ONERA M6 SA RANS 1.08M cells | 57 min on one A100 | README |
| Newton step (with cyclic reduction introduced) | RAE2822 136 → 21.5 ms, M6 135k 186 → 127 ms | CHANGELOG |
| Force-based convergence | RAE2822 6000 → 940 iterations, 841 → 57 s, same forces | CHANGELOG |
| Multi-GPU | M6 1.08M, 1.8x on 4 V100, memory 1/4 per GPU. CRM 3.6M at 2.2 s/step on 2 A100 | CHANGELOG |

## Techniques
1. **Matrix-free Newton-Krylov** (`solvers/implicit.py`): at every Newton step, one `jax.linearize` builds the operator `vol/dt·dU + jvp(dU)`, and the whole Krylov solve reuses it.
2. **Device-loop GMRES** (`krylov.py::gmres_right`): Arnoldi runs with `fori_loop` and restarts with `while_loop`, so there is no host synchronization. Because the preconditioning is on the right, it minimizes the true residual.
3. **Cyclic-reduction line preconditioner** (`core/linalg.py::factor_cyclic_reduction`, `solve_cyclic_reduction`): the sequential Thomas sweep was replaced with parallel cyclic reduction. The solution agrees to rounding level and the Newton step became 6.3x faster.
4. **Separating factorization and application**: factorization once per Newton step, application at every Krylov iteration.
5. **Small blocks by elementwise products** (`SMALL_BLOCK=8`): batched GEMM launches a vendor GEMM per product, while elementwise products and sums are fused by XLA with the neighboring operations.
   ```python
   if block.shape[-1] <= SMALL_BLOCK:
       return jnp.sum(block * vector[..., None, :], axis=-1)
   ```
6. **Slabs and halos** (`numerics/slabs.py`): inside `shard_map`, 2 rows are exchanged with `ppermute`. XLA handles the rest of the partitioning.
7. **vmap angle-of-attack sweep** (`sweep.py`): uses `NamedSharding` and warm-starts from the previous point's solution. Finished slots still cost, so the batch is shrunk and recompiled once.
8. **Force-based convergence** (`core/config.py::forces_tol=1e-4`).
9. **Tangent sensitivity and defect correction** (`solvers/sensitivity.py`): uses the property R(U*(p),p)=0. One linear solve per parameter, using the solver's own Newton linear solve as an approximate inverse and iterating x←x+G(b−Ax). According to the documentation, Krylov stagnates with the exact Jacobian of a second-order-accurate scheme.

## Verification and measurement
- `validation/cases/*` has case, numerical and reference JSON (source, tolerance, grid level). The solver code does not know the verification cases. Example result: NACA0012 CL 1.09076 vs CFL3D 1.09112.
- Tests have three tiers: unit, MMS verification and validation.
- `scripts/benchmark.py`: compiles per component and reports ms and ns/cell measured with `block_until_ready`. `--batches` writes steady-state throughput as JSON together with the git revision and environment information.

## Anti-patterns
- Judging convergence by the residual alone wastes thousands of iterations even after the forces have stabilized.

## Use in training
- Differentiable implicit environments: a single linearize and a device while_loop Krylov.
- Small per-environment matrices: elementwise products.
- Gradients through a convergent inner solver: obtain them by implicit differentiation rather than backpropagating through the iterations.
- Terminate early based on the output quantity.

## Sources
- https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/implicit.py
- https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/krylov.py
- https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/core/linalg.py
- https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/sensitivity.py
- https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/CHANGELOG.md
