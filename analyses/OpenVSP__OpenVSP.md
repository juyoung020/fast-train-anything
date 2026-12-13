# OpenVSP/OpenVSP

## Overview
A parametric aircraft geometry tool from NASA (900 stars, C++). Its value for training speedup lies in accelerating the interaction computation of the built-in aerodynamic solver VSPAERO. Geometry and GUI are irrelevant.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None | - | - |

## Techniques
1. **Agglomerated multipole (AGMP)**: `vsp_aero/Solver/VSP_Solver.C::CreateSurfaceVorticesInteractionList`: stack traversal from coarse agglomeration levels; if `FarAway_*(length + center offset) <= distance`, the level's loop represents it, otherwise go to children. Supersonic uses 4x FarAway.
2. **List freezing**: `FreezeMultiPoleAtIteration_`.
3. **Matrix-free preconditioned GMRES**: `GMRES_Solver(…, 3 outer, 500 restart …)`, residual reduction 0.1 (per wake iteration), MATCON block preconditioner (`MatPrecon.C`) or Jacobi.
4. **OpenMP dynamic**: `schedule(dynamic)` on all interaction loops, array reduction for adjoint accumulation.
5. **Adjoint gradient**: `AdjointGradient.C`, compared with complex step in TestCases.

## Verification and measurement
- `src/vsp_aero/TestCases/*/TestIt`, complex-step gradient comparison.

## Anti-patterns
- Single file of 36 thousand lines.

## Sources
- https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/VSP_Solver.C
- https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/MatPrecon.C
- https://github.com/OpenVSP/OpenVSP/tree/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/TestCases
