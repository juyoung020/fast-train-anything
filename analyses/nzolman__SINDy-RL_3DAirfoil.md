# nzolman/SINDy-RL_3DAirfoil

## Overview
Companion code for SINDy-RL 3D airfoil gust mitigation. Its own PyTorch PPO, POD 2 modes + SINDy surrogate, alternating 1 real : 5 surrogate.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None | - | - |

## Techniques
1. **Real/surrogate alternation**: `train.py` phase management, `sindy_phases_per_real_episode: 5`, 640 CFD substeps per control.
2. **POD observation compression**: `utils_train.py::setup_pod_preprocessing`, n_modes=2.
3. **bagging ensemble**: n_models 20.

## Verification and measurement
- `sindy/test_sindy.py`.

## Anti-patterns
- The surrogate phase is also serial PPO (estimated).

## Sources
- https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/train.py
- https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/utils_train.py
- https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/configs/config_naca0012_3D_Re1000_ppo.yaml
