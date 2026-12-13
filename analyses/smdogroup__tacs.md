# smdogroup/tacs analysis (relevance: partial)

## Overview
Parallel FEM for composite structures + adjoint gradients (C++/MPI, Python wrapper). Commit `3bd1f4d`. No speed claims.

## Techniques
1. **Per-block-size unrolled kernels** `src/bpmat/BCSRMatFact{1..8}.cpp`, `BCSRMatMult*.cpp`: a 3x3 block product is unrolled into 9 scalars and kept in registers.
2. **Dynamic work-queue threads** `src/TACSAssembler_thread.cpp::schedPthreadJob`: one element at a time through a mutex counter, per-thread buffers preallocated. But the global addition is under a mutex (anti-pattern).
3. **Complex-step verification** `src/TacsComplexStep.h`: `TacsScalar=complex` build, redefinition of atan and others.
4. **Matrix-free operators** `src/TACSMatrixFreeMat.h`.
5. **Renumbering (AMD/ND/RCM)** `src/TACSAssembler.cpp`, **parallel Schur-complement solve and multigrid** `TACSSchurMat`, `TACSMg`.

## Use in training
Specializing small fixed-size matrix kernels, verifying differentiable simulation with complex steps, and distributing collection queues in CPU environments.

## Sources
- https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/bpmat/BCSRMatFact3.cpp
- https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TACSAssembler_thread.cpp
- https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TacsComplexStep.h
- https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TACSMatrixFreeMat.h
