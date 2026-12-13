# Multirate integration with PERK (paired explicit RK) built by stability-polynomial optimization (`paired-explicit-rk`)

- Category: `algo-selection`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: PERK (paired explicit RK) multirate integration made by stability-polynomial optimization

## Cases

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [src/time_integration/paired_explicit_runge_kutta/paired_explicit_runge_kutta.jl · AbstractPairedExplicitRK / calculate_cfl](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/time_integration/paired_explicit_runge_kutta/paired_explicit_runge_kutta.jl), [src/time_integration/paired_explicit_runge_kutta/polynomial_optimizer.jl · bisect_stability_polynomial (Convex+ECOS extension)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/time_integration/paired_explicit_runge_kutta/polynomial_optimizer.jl)
- Use in training: Raise the allowable dt per step with an explicit RK optimized to the spectrum to cut RHS call count
- Pitfalls: dt_opt must be provided

