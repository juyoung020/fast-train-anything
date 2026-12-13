# Check 90 parts against analytic (69) and independent-kernel FreeCAD (21) by volume, area, centroid, bbox (rel 1e-3) and Hausdorff distance (`independent-oracle-tests`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Compare 90 parts against analytical solutions (69) and the independent-kernel FreeCAD (21) by volume, area, center of mass, bbox (relative 1e-3) and Hausdorff distance

## Cases

### [tangency-labs/solidcraft](../../analyses/tangency-labs__solidcraft.md)

- Evidence: [docs/oracle.md · cargo xtask oracle](https://github.com/tangency-labs/solidcraft/blob/b019c2ef179c69ed240353e31017f489f26e9f9c/docs/oracle.md)
- Use in training: Take simulation-port verification references from analytical solutions and independent implementations rather than your own implementation.
- Pitfalls: If the reference values are changed, earlier pass records must be rerun to be valid (stated in the docs)

