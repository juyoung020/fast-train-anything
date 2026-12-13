# iff-gsc/LADAC

## Overview
A MATLAB/Simulink aircraft dynamics and control library. The only acceleration technique is the precomputation of the real-time VLM wing model.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None (description of "relatively low computational cost") | aerodynamics/vlm_wing/README.md | - |

## Techniques
1. **AIC precomputation + linear sideslip correction**: `vlm_wing/interim_results/wingSetInterimResults.m` builds the AIC (β=0) and the β=±1° difference, and `state/wingSetAeroState.m` `AIC + Δ·|β|/β_infl`. Online AIC updates are unsupported.
2. **Airfoil map interpolation**: `airfoil/wingAirfoilMapInterpCoeff.m`.
3. **ArduPilot code generation**: `interfaces/ArduPilot_custom_controller`.

## Verification and measurement
- `vlm_wing/verification/` theory comparison script.

## Anti-patterns
- Not applicable.

## Sources
- https://github.com/iff-gsc/LADAC/blob/1a295a82ecdf70acfc296e959cc011cf12eedbf4/aerodynamics/vlm_wing/interim_results/wingSetInterimResults.m
- https://github.com/iff-gsc/LADAC/blob/1a295a82ecdf70acfc296e959cc011cf12eedbf4/aerodynamics/vlm_wing/state/wingSetAeroState.m
