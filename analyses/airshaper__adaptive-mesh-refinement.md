# airshaper/adaptive-mesh-refinement analysis

## Overview
OpenFOAM v2012 motorBike case. snappyHexMesh is split into two stages, castellated (baffle) and snap; the first CFD result is mapped onto the castellated mesh, refined with `dynamicRefineFvMesh` using the `refVal` indicator, and snapped again. relevance: partial (the code is configuration and shell scripts).

## Speed claims
| Claim | Source |
|---|---|
| Qualitative ("greatly reduce the computational cost"), no numbers | README.md |

## Techniques
- **Indicator × cell length (error-indicator-adaptive-refinement)**: in the `preProcess` coded functionObject, `refVal = V^(1/3) · |curl U|` (or `|grad p|`). Suppresses infinite refinement of small cells. `dynamicMeshDict`: lowerRefineLevel 1, maxRefinement 7, maxCells 1e7, nBufferLayers 2.
- **Coarse solve → map → refine → re-snap (coarse-solve-then-refine-restart)**: `mapFieldsPar` of `Allrun`, polyMesh file copy and path sed substitution.
- Use in training: allocate the cell budget of data-generation simulations based on an indicator.

## Verification
- Nothing beyond checkMesh (nonOrthoAngle).

## Sources
- https://github.com/airshaper/adaptive-mesh-refinement/blob/f24babf10b4c98b90fae14b8c6e340b7ca48fa84/primal_refinement/system/preProcess
- https://github.com/airshaper/adaptive-mesh-refinement/blob/f24babf10b4c98b90fae14b8c6e340b7ca48fa84/primal_refinement/constant/dynamicMeshDict
- https://github.com/airshaper/adaptive-mesh-refinement/blob/f24babf10b4c98b90fae14b8c6e340b7ca48fa84/primal_run/Allrun
