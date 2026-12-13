# Select refinement targets by flow indicator x cell length (V^(1/3)): compute only where needed (`error-indicator-adaptive-refinement`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Select refinement targets by flow indicator x cell length (V^(1/3)); spend compute only where needed

## Cases

### [airshaper/adaptive-mesh-refinement](../../analyses/airshaper__adaptive-mesh-refinement.md)

- Evidence: [primal_refinement/system/preProcess · createRefVal](https://github.com/airshaper/adaptive-mesh-refinement/blob/f24babf10b4c98b90fae14b8c6e340b7ca48fa84/primal_refinement/system/preProcess), [primal_refinement/constant/dynamicMeshDict · lowerRefineLevel](https://github.com/airshaper/adaptive-mesh-refinement/blob/f24babf10b4c98b90fae14b8c6e340b7ca48fa84/primal_refinement/constant/dynamicMeshDict)
- Use in training: When generating CFD/sim training data, cut cell count with indicator-based local refinement instead of uniform high resolution. The 'indicator x size' normalization idea also applies to RL state grids and point placement.
- Pitfalls: Lower thresholds (lowerRefineLevel) must be set by hand (curlU 1, gradp 10)
- Pitfalls: maxCells 1e7 and maxRefinement 7 caps must match the snappyHexMesh stage

```
// multiply the refinement value with the third root of the cell volume
// This is to discourage the algorithm to keep refining cells that are already small
refVal[celli] = pow(v[celli], 1.0/3.0) * magCurlU[celli];
```

