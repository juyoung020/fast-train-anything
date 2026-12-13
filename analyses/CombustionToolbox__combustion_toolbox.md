# CombustionToolbox/combustion_toolbox analysis (relevance: partial)
MATLAB combustion, shock wave and rocket tool. Commit `fe1c1c6`. Speed figures not confirmed.

## Techniques
1. **Reduced Newton Gibbs minimization** `+equilibrium/@EquilibriumSolver/equilibriumGibbs.m`: reduction by element Lagrange multipliers, log-mole updates, relaxation factor, `linsolve(opts.SYM)`, and on NaN the species set is restored and retried.
2. **Active-set removal of trace species** `updateTemp`, `removeElements`.
3. **Warm start from the previous solution** `molesGuess` lower-bound handling.
4. **Sensitivity by reusing the converged Jacobian** `equilibriumDerivatives.m`.

## Use in training
Shrink the constrained inner solve (active set), initialize from the previous solution, and get sensitivities by implicit differentiation.

## Sources
- https://github.com/CombustionToolbox/combustion_toolbox/blob/fe1c1c68db50fbd5788c0d860366ce9357889685/%2Bcombustiontoolbox/%2Bequilibrium/%40EquilibriumSolver/equilibriumGibbs.m
