# hp-adaptive mesh refinement from interval-midpoint residuals (collocation) (`hp-mesh-refinement`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: hp adaptive mesh refinement from interval-midpoint residuals (orthogonal collocation)

## Cases

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- Evidence: [src/archimedes/experimental/coco/mesh_refinement.py · refine_mesh_bisection](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/experimental/coco/mesh_refinement.py)
- Use in training: Solve trajectory-optimization reference solutions (expert-demo generation) on a coarse mesh first and split only high-error intervals
- Pitfalls: experimental module

```
"""hp-adaptive mesh refinement based on Darby et al (2011)"""
def midpoint_residuals(ocp, domain, sol): ...
```

