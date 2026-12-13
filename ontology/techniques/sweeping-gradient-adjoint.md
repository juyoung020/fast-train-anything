# Sweeping gradient method for ODEs with events (backward adjoint via interpolation of the forward solution) (`sweeping-gradient-adjoint`)

- Category: `differentiation`
- Bottleneck: `memory-capacity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Sweeping gradient method for ODEs with events (reverse adjoint using forward-solution interpolation)

## Cases

### [nasa/condor](../../analyses/nasa__condor.md)

- Evidence: [src/condor/solvers/sweeping_gradient_method.py · ResultInterpolant / AdjointResult](https://github.com/nasa/condor/blob/272b8d5c86e49f8fa5682433fca2d3ea6a3b3808/src/condor/solvers/sweeping_gradient_method.py), [src/condor/implementations/sgm_trajectory.py · sgm_trajectory](https://github.com/nasa/condor/blob/272b8d5c86e49f8fa5682433fca2d3ea6a3b3808/src/condor/implementations/sgm_trajectory.py)
- Use in training: A way to get adjoint gradients in trajectory optimization and differentiable sims even when there are events (phase transitions).
- Pitfalls: The forward solution is kept as piecewise splines and evaluated during reverse integration - interpolation error becomes gradient error

