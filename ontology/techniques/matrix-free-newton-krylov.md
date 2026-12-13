# JVP-based matrix-free solve (`matrix-free-newton-krylov`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 3

Also known as: A matrix-free operator by assembler matrix-vector product / One jax.linearize per Newton step, its JVP reused across the whole Krylov solve / When an iterative linear solver is selected, do matrix-free solves with a JVP/VJP-based JacobianOperator without building a dense Jacobian

## Cases

### [SciML/NonlinearSolve.jl](../../analyses/SciML__NonlinearSolve.jl.md)

- Evidence: [lib/NonlinearSolveBase/src/jacobian.jl · construct_jacobian_cache](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/jacobian.jl)
- Use in training: In implicit steps of large-state CFD, FEM and multibody systems, compute the Newton step without O(N^2) Jacobian memory and construction cost.
- Pitfalls: Using matrix-free GMRES without a preconditioner on an ill-conditioned system explodes the Krylov iteration count, so a custom SciMLOperator or a sparse preconditioner is needed

```
elseif !needs_jac
    JacobianOperator(_prob, fu, u; jvp_autodiff = _jvp_ad, vjp_autodiff = _vjp_ad)
```

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- Evidence: [src/jaxrans/solvers/implicit.py · residual, jvp = jax.linearize(operator.residual, U); volume_over_dt[None] * dU + jvp(dU)](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/implicit.py)
- Use in training: For differentiable implicit sim steps, one linearize + repeated JVPs without assembling the Jacobian.
- Pitfalls: jacobian_source allows a lower-order approximate Jacobian, with an accuracy/stability trade-off.

### [smdogroup/tacs](../../analyses/smdogroup__tacs.md)

- Evidence: [src/TACSMatrixFreeMat.h · TACSMatrixFreeMat::mult](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TACSMatrixFreeMat.h)
- Use in training: Skip storing the global matrix in Krylov solves of large structural sims

