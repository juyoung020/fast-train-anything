# nzolman/sindy-rl

## Overview
SINDy-RL paper code. A Dyna structure that raises sample efficiency in an expensive environment (fluid): a representative case of the "reduce real simulation calls" family in training speedup.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None (sample-efficiency numbers are in the paper) | README.md | - |

## Techniques
1. **Dyna + sparse surrogate environment**: `sindy_rl/dyna.py`, `env.py::BaseSurrogateEnv`, `dyn_fit_freq: 10`.
2. **bagging ensemble validation**: `dynamics.py::validate_ensemble` safe members by MSE criterion, median/random coefficients.
3. **Reset from the buffer**: `env.py::reset`.
4. **Sparse policy distillation**: `sparse_policy/`.
5. **PBT** — `pbt_dyna.py`.

## Verification and measurement
- 20 trials per experiment, benchmark figure scripts.

## Anti-patterns
- Surrogate model divergence (detected with a 1e6 cap), ray version pinned.

## Sources
- https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/dyna.py
- https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/dynamics.py
- https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/env.py
