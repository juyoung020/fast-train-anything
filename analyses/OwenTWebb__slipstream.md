# OwenTWebb/slipstream

commit `11a127cfa138ca7a73b39753df79719809ca4c9b` · Python(FastAPI)+OpenFOAM · relevance: partial

## Overview
A desktop virtual wind tunnel with STL → snappyHexMesh → simpleFoam (k-ω SST) / rhoSimpleFoam / rhoCentralFoam. Propeller actuator disk, trim solver, mesh-independence sweep. The solver itself is OpenFOAM; speed comes from operational techniques.

## Speed claims
| Source | Value |
|---|---|
| README.md | "auto-stop when converged, saving 30–40% of solve time" (conditions not stated) |

## Techniques
1. **Automatic stop based on the objective quantity (objective-based-convergence)**: `backend/app/runner.py`: trailing 60 Cd std < max(0.002, 0.005·|mean|), judgment forbidden before 40% of the budget, and the `stopAt` of `controlDict` is changed to `writeNow` (runTimeModifiable) for a clean shutdown.
2. **Early detection of nonphysical solutions (physical-sanity-early-abort, new technique)**: `_speed_not_physical`: Umax > 10·U0 (iteration ≥ max(100, 0.4·budget)). Measured values in comments: a broken geometry's cavity jet is 900x the free stream; even a normal run has a 501 m/s spike at its second start iteration (gone within 25 iterations), and propeller disks up to 80 iterations.
3. **Mesh-independence sweep (mesh-independence-sweep, new technique)**: `backend/app/mesh.py` `next_step`, tolerance 2%.
4. **Cleanup of failed-run artifacts (failed-run-artifact-cleanup, new technique)**: `_clean_if_failed`.
5. Parallel meshing: `decomposePar` + `mpirun -np n snappyHexMesh -parallel`.

## Use in training
Early termination on the variance of an evaluation-metric window, blocking diverged rollouts by monitoring physical limits, and choosing data-generation resolution by the accuracy tolerance.

## Anti-patterns
A convergence criterion that looks only at residuals misses contaminated force integrals (code comment).

## Sources
- https://github.com/OwenTWebb/slipstream/blob/11a127cfa138ca7a73b39753df79719809ca4c9b/backend/app/runner.py
- https://github.com/OwenTWebb/slipstream/blob/11a127cfa138ca7a73b39753df79719809ca4c9b/backend/app/mesh.py
- https://github.com/OwenTWebb/slipstream/blob/11a127cfa138ca7a73b39753df79719809ca4c9b/README.md
