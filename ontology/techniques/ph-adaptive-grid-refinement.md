# Per-interval error estimate, raise order by P = log(error/tol)/log(order) for p refinement, split intervals (h) on overflow (`ph-adaptive-grid-refinement`)

- Category: `convergence-control`
- Bottleneck: `algorithmic-complexity`, `iteration-count`
- Repositories: 1

Also known as: After per-segment error estimation, refine p by degree increase P = log(error/tolerance)/log(degree), and split the segment (h) if it overflows

## Cases

### [OpenMDAO/dymos](../../analyses/OpenMDAO__dymos.md)

- Evidence: [dymos/grid_refinement/ph_adaptive/ph_adaptive.py · PHAdaptive.refine (P[refine_seg_idxs] = np.log(max_rel_error / tol) / np.log(order)), split_segments](https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/dymos/grid_refinement/ph_adaptive/ph_adaptive.py), [dymos/grid_refinement/error_estimation.py · error estimation](https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/dymos/grid_refinement/error_estimation.py)
- Use in training: Do not raise the sim/trajectory resolution globally - refine only the high-error segments (adaptive resolution).

