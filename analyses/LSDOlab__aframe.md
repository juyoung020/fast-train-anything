# LSDOlab/aframe analysis

## Overview
1D beam frame analysis from UCSD LSDO Lab. Written as a CSDL computational graph, so automatic adjoint differentiation and JAX-backend execution are possible. relevance: partial.

## Speed claims
None.

## Techniques
- **Batched einsum element matrices** (`beam.py` `_transform`): (elements,12,12) TᵀKT with two einsums.
- **Rank-wise scatter-add assembly** (`frame.py` `_scatter_add`): CSDL slices cannot have duplicate indices → entries at the same position are grouped by rank, and set only as many times as the maximum multiplicity.
- **Graph adjoint linear solve** (`Frame.solve` → `csdl.solve_linear`).

## Verification and measurement
- Golden-value regression (reference.npz, relaxed rtol for gradients), JAX vs inline comparison, FD gradient comparison, analytic solutions.

## Anti-patterns
- Dense global K.

## Sources
- https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/aframe/core/frame.py
- https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/aframe/core/beam.py
- https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/tests/test_regression.py
- https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/tests/test_jax.py
