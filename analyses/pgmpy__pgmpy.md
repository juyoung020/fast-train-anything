# pgmpy/pgmpy

## Overview
A Bayesian network library. The only part related to speed is the exact inference path.

## Speed claims
None.

## Techniques
- **prune-then-einsum-contraction**
  - Calling `VariableElimination.query` of `ExactInference.py` with `elimination_order="greedy"` proceeds in the following order.
    1. Prune nodes irrelevant to the query with `_prune_bayesian_model` and reduce the evidence.
    2. Turn the factors into an einsum expression.
    3. Compute with `opt_einsum.contract(..., optimize="greedy")`.
  - Classical heuristics such as MinFill remain as a separate elimination path.
- **switchable-array-backend**: `utils/compat_fns.py` switches between numpy and torch backends.

## Verification and measurement
It uses pytest. No benchmarks.

## Use in training
Leave chains of products and sums of large tensors to contraction-path optimization. Before that, cut out the parts that do not affect the result.

## Sources
- https://github.com/pgmpy/pgmpy/blob/7d66863a2a1ad3d8ba8e8181b6029f67b79bf0ca/pgmpy/inference/ExactInference.py
- https://github.com/pgmpy/pgmpy/blob/7d66863a2a1ad3d8ba8e8181b6029f67b79bf0ca/pgmpy/inference/base.py
- https://github.com/pgmpy/pgmpy/blob/7d66863a2a1ad3d8ba8e8181b6029f67b79bf0ca/pgmpy/utils/compat_fns.py
