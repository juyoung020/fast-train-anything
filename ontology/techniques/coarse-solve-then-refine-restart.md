# Coarse-mesh first solve -> field mapping -> refinement -> resnap, then second solve (`coarse-solve-then-refine-restart`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Coarse-mesh first solve -> field mapping -> refinement -> re-snap then second solve

## Cases

### [airshaper/adaptive-mesh-refinement](../../analyses/airshaper__adaptive-mesh-refinement.md)

- Evidence: [primal_run/Allrun · mapFieldsPar](https://github.com/airshaper/adaptive-mesh-refinement/blob/f24babf10b4c98b90fae14b8c6e340b7ca48fa84/primal_run/Allrun)
- Use in training: Multi-fidelity flow - train/explore first on low-resolution sims, then raise only regions of interest to high resolution.
- Pitfalls: Second solve re-initializes with potentialFoam, so the first solution is not used as a warm start (per script)

```
runParallel $decompDict -s "refinement" mapFieldsPar -sourceTime 'latestTime'           -fields '(p U k nut omega)' ../primal_run
```

