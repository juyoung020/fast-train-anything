# Switch locally to stabilizing volume integrals only where the entropy residual is positive (`entropy-guided-blending`)

- Category: `kernel-structure`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Switch locally to the stabilized volume integral only when the entropy residual is positive

## Cases

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [src/solvers/dgsem/calc_volume_integral.jl · if entropy_residual > 0 … volume_integral_stabilized](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem/calc_volume_integral.jl)
- Use in training: Run expensive stabilization and correction paths per entity only when an indicator shows a problem

