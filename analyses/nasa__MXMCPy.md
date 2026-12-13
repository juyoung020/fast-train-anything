# nasa/MXMCPy

## Overview
A library optimizing sample allocation for multi-fidelity Monte Carlo (MFMC, MLMC, ACV-IS/MF/RD families). It estimates the mean of an expensive high-fidelity model with lower variance at the same cost by using the correlation of cheap models.

## Speed claims
None (the README only describes "leveraging faster, low-fidelity models for speedup").

## Techniques
1. **MFMC closed-form allocation**: `mfmc.py::_calculate_sample_ratios`, consistency condition `_model_indices_are_consistent`.
2. **autograd gradients**: in `acv_optimizer.py::_compute_objective_function` torch `variance.backward()` → SLSQP `jac=True`.
3. **Two-stage SLSQP → Nelder-Mead**: `util/generic_numerical_optimization.py`.
4. **Model subset selection**: `model_selection.py`.

Use in training: when the cost of precise simulation evaluation is large, use an approximate simulation as a control variate to reduce the variance of policy evaluation (multi-fidelity evaluation for sim-to-real).

## Verification
- `tests/unit` unit tests.

## Sources
- https://github.com/nasa/MXMCPy/blob/5b5d0d74106f8701d951d00aa64a8b06d0dc8666/mxmc/optimizers/mfmc.py
- https://github.com/nasa/MXMCPy/blob/5b5d0d74106f8701d951d00aa64a8b06d0dc8666/mxmc/optimizers/approximate_control_variates/acv_optimizer.py
- https://github.com/nasa/MXMCPy/blob/5b5d0d74106f8701d951d00aa64a8b06d0dc8666/mxmc/util/generic_numerical_optimization.py
