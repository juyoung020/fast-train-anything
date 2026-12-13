# mdolab/dafoam

## Overview
An OpenFOAM + CoDiPack AD discrete-adjoint MDO framework. The core is a Jacobian-free adjoint and approximate-matrix preconditioning.

## Speed claims
"Jacobian-free discrete adjoint ... competitive speed, scalability" (README, qualitative).

## Techniques
1. **Jacobian-free adjoint**: in `DASolver.C::initializedRdWTMatrixFree`, PETSc `MatCreateShell`, and `dRdWTMatVecMultFunction` does a VJP by reverse-mode AD. The tape is reinitialized for every product.
2. **Approximate-Jacobian preconditioning**: dRdWTPC with `calcdRdWT(isPC=1)`, `DALinearEqn.C::createMLRKSP` GMRES + ASM (overlap) + ILU (fill 1~2), nd/rcm reordering.
3. **Distance-2 coloring**: `DAColoring.C::parallelD2Coloring` (for computing the PC matrix).
4. **Discrete adjoint gradients**: independent of the number of design variables.
5. `CODI_ADR`/`CODI_ADF` builds from the same source.

## Verification
- reg_tests CI (badge), codecov.

## Sources
- https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DASolver/DASolver.C
- https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DALinearEqn/DALinearEqn.C
- https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DAColoring/DAColoring.C
