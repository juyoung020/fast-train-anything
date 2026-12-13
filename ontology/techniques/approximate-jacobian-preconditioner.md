# ASM+ILU(k) preconditioning with an approximate (low-order) Jacobian dRdWTPC, GMRES (`approximate-jacobian-preconditioner`)

- Category: `linear-algebra`
- Bottleneck: `ill-conditioning`, `iteration-count`, `memory-capacity`
- Repositories: 1

Also known as: ASM+ILU(k) preconditioning from an approximate (low-order) Jacobian dRdWTPC, GMRES

## Cases

### [mdolab/dafoam](../../analyses/mdolab__dafoam.md)

- Evidence: [src/adjoint/DALinearEqn/DALinearEqn.C · createMLRKSP (gmresRestart, asmOverlap, pcFillLevel, jacMatReOrdering)](https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DALinearEqn/DALinearEqn.C), [src/adjoint/DASolver/DASolver.C · calcdRdWT(isPC=1)](https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DASolver/DASolver.C)
- Use in training: Keep the exact operator matrix-free and build the preconditioner from a cheap approximate matrix, separately.
- Pitfalls: Fill level above 2 grows memory exponentially
- Pitfalls: Matrix reordering (nd, rcm) saves memory

```
pcFillLevel: how many leve fill-in to use for PC. This is a critical
parameters for convergence rate. Usually set it to 1. Setting it to a higher
number increase the convergence, however, the memory usage generally grows exponetially.
```

