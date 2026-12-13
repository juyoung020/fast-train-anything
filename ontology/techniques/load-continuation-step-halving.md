# Load continuation raising σ from 0 to 1; on convergence failure halve step and restore previous state, stop at min step (`load-continuation-step-halving`)

- Category: `warm-start-continuation`
- Bottleneck: `correctness-risk`, `iteration-count`
- Repositories: 1

Also known as: Continuation raising load factor sigma from 0->1; on convergence failure halve the step and restore the previous state, stopping at the minimum step

## Cases

### [luizpancini/AeroBeams.jl](../../analyses/luizpancini__AeroBeams.jl.md)

- Evidence: [src/SystemSolver.jl · lss.σStep = clamp(lss.σStep/2, minLoadFacStep, ...)](https://github.com/luizpancini/AeroBeams.jl/blob/285efa818b70a610ab5d2fcfbece14340ec4bb72/src/SystemSolver.jl)
- Use in training: For strongly nonlinear initial conditions (large deformation, trim), ramp the load in stages using the previous converged solution as the initial guess
- Pitfalls: Aborts with "Load stepping algorithm stuck" at the minimum step

