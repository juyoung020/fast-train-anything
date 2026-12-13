# mathLab/ATHENA

## Overview
A dimensionality-reduction library for high-dimensional parameter spaces (AS, KAS, NLL, local AS). The speed approach is "reduce input dimensions to make downstream surrogates and optimization cheap".

## Speed claims
None.

## Techniques
1. **Active subspace**: `subspaces.py::_build_decompose_cov_matrix`: SVD of the weighted gradient matrix, `active.py::fit` (exact/local).
2. **Automatic switch to randomized SVD**: `_check_rsvd`: comparison of complexity formulas + a threshold of 10 thousand.
3. **frequent directions sketch**: `active.py::_frequent_directions`: streams the gradient generator into a sketch of dim columns.
4. **Bootstrap intervals**: `_compute_bootstrap_ranges` (n_boot=100).
5. KAS: AS after a random feature map (`feature_map.py`).

Use in training: reduce the effective dimension of reward-weight and design-variable HPO.

## Verification and measurement
- Unit tests (estimated); the bootstrap intervals are their own reliability metric.

## Sources
- https://github.com/mathLab/ATHENA/blob/bfd14a1bdad66bfac8b34164ee5603bdbf74bdad/athena/subspaces.py
- https://github.com/mathLab/ATHENA/blob/bfd14a1bdad66bfac8b34164ee5603bdbf74bdad/athena/active.py
