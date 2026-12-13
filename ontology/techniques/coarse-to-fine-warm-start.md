# Interpolate the previous solution onto each refined grid as the initial guess (re-solve) (`coarse-to-fine-warm-start`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: At each mesh-refinement iteration, interpolate the previous solution onto the new mesh as the initial guess (re-solve)

## Cases

### [OpenMDAO/dymos](../../analyses/OpenMDAO__dymos.md)

- Evidence: [dymos/grid_refinement/refinement.py · prev_soln → phs.load_case(prev_soln) (Interpolate the previous solution onto the new grid)](https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/dymos/grid_refinement/refinement.py)
- Use in training: A multi-stage continuation that uses the coarse-resolution solution as the initial guess for finer resolution.

