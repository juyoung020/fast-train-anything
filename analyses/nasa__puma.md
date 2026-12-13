# nasa/puma

## Overview
A NASA tool that computes material properties (conductivity, diffusion, elasticity) from voxel microstructure. The core is C++ (OpenMP), and a Python version pumapy exists separately. What is worth seeing is the linear-system solve path.

## Speed claims
None.

## Techniques
- **matrix-free-operator-reused-scratch** (`isotropic_conductivity.py::setup_cond_matrices`)
  - A matvec written in Cython is wrapped with `LinearOperator` and solved without storing the matrix.
  - The scratch buffers for face computation, `hy` and `hz`, are reused at every multiplication.
  - The output buffer is newly allocated every time. According to a comment, this is because bicgstab reads the result of the first product again after computing the second.
- **openmp-matrix-free-stencil**: the C++ `FV_AMatrix::A_times_X` runs with an OpenMP parallel for.
- **jacobi-preconditioner**: the reciprocal of the diagonal is used as the preconditioner. If a diagonal is 0 it is replaced with 1.
- **physics-informed-initial-guess**: the initial guess is the linear distribution `i/(len_x-1)`.
- **harmonic-mean-nan-guard**: if 0/0 occurs in the harmonic mean, it is treated as 0 with `nan_to_num`.
- **throttled-solver-callback-strict-fail** (`physics_models/utils/linear_solvers.py`)
  - The iteration callback only counts iterations.
  - It throws an exception if the result is non-finite, did not converge, or hit breakdown.

## Verification and measurement
Has unit tests. No benchmarks.

## Anti-patterns
C++ BiCGSTAB only prints a warning and continues even if NaN or non-convergence occurs.

## Use in training
The basic form for solving grid-based pressure and diffusion substeps matrix-free. Beware of the buffer-reuse pitfall.

## Sources
- https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/python/pumapy/physics_models/finite_volume/isotropic_conductivity.py
- https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/cpp/src/utilities/solvers/fv_diffusion/fv_AMatrix.cpp
- https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/python/pumapy/physics_models/utils/linear_solvers.py
