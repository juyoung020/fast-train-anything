# Solve Gibbs minimization by Newton reduced to element Lagrange multipliers (log variables, relaxation, symmetric linsolve) (`reduced-newton-gibbs-minimization`)

- Category: `gradient-based`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Solve Gibbs minimization with a Newton method reduced to element Lagrange multipliers (log variables, relaxation, symmetric linsolve)

## Cases

### [CombustionToolbox/combustion_toolbox](../../analyses/CombustionToolbox__combustion_toolbox.md)

- Evidence: [+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumGibbs.m · equilibriumGibbs/equilibriumLoop](https://github.com/CombustionToolbox/combustion_toolbox/blob/fe1c1c68db50fbd5788c0d860366ce9357889685/+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumGibbs.m)
- Use in training: Solve sparse constrained optimization (mass conservation, element balance) in a reduced system, shrinking the matrix to the number of elements
- Pitfalls: On NaN/Inf solutions, remove ions, restore the initial species set and retry (up to 3 times)
- Pitfalls: Condensed phases are handled with a slack variable (tau) and a separate loop

```
J = update_matrix_J(A0_T, J22, N, NP, indexGas, indexCondensed, NS - NG, psi_j);
[x, ~] = linsolve(J, b, opts);   % opts.SYM = true
deltaGas = obj.relaxFactorGas(NP, N(indexGas), Delta_ln_nj, Delta_ln_NP);
N(indexGas) = N(indexGas) .* exp(deltaGas * Delta_ln_nj);
```

