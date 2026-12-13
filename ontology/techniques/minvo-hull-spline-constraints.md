# Convert B-spline control points to the MINVO basis so velocity and acceleration constraints become a few convex-hull vertices (`minvo-hull-spline-constraints`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Convert B-spline control points to the MINVO basis to express velocity/acceleration constraints with a few convex-hull vertices

## Cases

### [leggedrobotics/foci](../../analyses/leggedrobotics__foci.md)

- Evidence: [src/optimization/problem.py · minvo_hulls](https://github.com/leggedrobotics/foci/blob/0e38d7e253fd93650307457ca50270d76b497340/src/optimization/problem.py)
- Use in training: Replace continuous trajectory constraints over many sample points with hull-vertex constraints to reduce constraint count.

