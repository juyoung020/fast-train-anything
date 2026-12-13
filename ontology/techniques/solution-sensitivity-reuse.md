# Reuse the converged Jacobian to get analytic dN/dT, dN/dp sensitivities at no extra cost (`solution-sensitivity-reuse`)

- Category: `differentiation`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Reuse the converged Jacobian to compute analytic sensitivities dN/dT, dN/dp at no extra cost

## Cases

### [CombustionToolbox/combustion_toolbox](../../analyses/CombustionToolbox__combustion_toolbox.md)

- Evidence: [+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumDerivatives.m · equilibriumDerivatives](https://github.com/CombustionToolbox/combustion_toolbox/blob/fe1c1c68db50fbd5788c0d860366ce9357889685/+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumDerivatives.m)
- Use in training: Get implicit-function-theorem sensitivities from the inner solve's converged Jacobian

