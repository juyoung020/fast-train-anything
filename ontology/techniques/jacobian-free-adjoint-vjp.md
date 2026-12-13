# Compute [dR/dW]^T·v matrix-free with a reverse-mode AD tape (MatShell) (`jacobian-free-adjoint-vjp`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

## Cases

### [mdolab/dafoam](../../analyses/mdolab__dafoam.md)

- Evidence: [src/adjoint/DASolver/DASolver.C · initializedRdWTMatrixFree, dRdWTMatVecMultFunction](https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DASolver/DASolver.C)
- Use in training: When solving adjoint linear systems in differentiable-PDE environments, pass the VJP as the Krylov operator instead of storing the Jacobian transpose.
- Pitfalls: The tape must be re-initialized for every matrix-vector product (globalADTape4dRdWTInitialized = 0)

```
MatCreateShell(PETSC_COMM_WORLD, localSize, localSize, PETSC_DETERMINE, PETSC_DETERMINE, this, &dRdWTMF_);
MatShellSetOperation(dRdWTMF_, MATOP_MULT, (void (*)(void))dRdWTMatVecMultFunction);
// We use the reverse-mode AD to compute vecY in a matrix-free manner
```

