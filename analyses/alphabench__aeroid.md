# alphabench/aeroid

## Overview
A Python package (NumPy/SciPy by default, JAX optional) that connects flight-test data + an ODE model → parameter estimation, uncertainty, validation and experimental design in a single line. Rather than speeding up simulation itself, the core is techniques for doing **simulation calibration (sim-to-real parameter fitting) quickly and honestly**.

## Speed claims
None. Instead there is an accuracy table that "pins every algorithm to an analytic solution" (README Validated Accuracy).

## Techniques
### JAX rollout (`jit-whole-step`, `host-precompute-stage-inputs`, `forward-mode-jacobian-few-params`)
- `src/aeroid/autodiff.py` `_JaxRollout`: RK4 stage times and controls are interpolated in advance on the host into `(n-1, substeps, 3, nu)` arrays, `lax.scan` + `jit`, `jacfwd` Jacobian. Only the scaled parameter vector is traced.
```python
_, trajectory = jax.lax.scan(interval, x0_j, (times_j, controls_j, dt_j))
self._jacobian = jax.jit(jax.jacfwd(outputs_fn))
```
- Pitfall: if x64 is not enabled, it silently computes in float32.

### Optimization mathematics (`decision-variable-scaling`, `svd-identifiability-truncation`, `fisher-information-experiment-design`)
- Nondimensionalization of parameters and initial values + `least_squares(method="trf", diff_step=1e-4)`.
- Warns of weakly identifiable combinations from the Jacobian SVD condition number.
- `slogdet(FIM)` D-optimal experimental design with differential evolution.

### Reproducibility (`seeded-bit-reproducible-stochastic`)

## Verification and measurement
- The table of comparisons with analytic solutions is itself the test suite (CI). README examples run unchanged as integration tests.

## Anti-patterns
- `_ensemble_sample` evaluates workers in a serial loop; half the ensemble could be evaluated in a batch.

## Use in training
When calibrating domain-randomization ranges with real data: use scaled space + exact Jacobian + identifiability SVD to fit only the "parameters the data can determine" and leave the rest to randomization.

## Sources
- https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/autodiff.py
- https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/estimation.py
- https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/inference.py
- https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/README.md
