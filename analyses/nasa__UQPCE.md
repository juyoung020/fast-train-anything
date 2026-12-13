# nasa/UQPCE

## Overview
A non-intrusive PCE surrogate UQ tool. Used inside an optimization loop as OpenMDAO components (mean, variance, CDF, CVaR, Sobol).

## Speed claims
None.

## Techniques
1. **PCE surrogate** (`pce/_helpers.py::solve_coeffs`): mean (order 0), variance and Sobol are computed directly from the coefficients → replaces Monte Carlo.
2. **Constant linear Jacobian** (`mdao/coeffcomp.py`): `declare_partials(val=(XᵀX)⁻¹Xᵀ)`.
3. **Stepwise term selection** (`pce/stats/model.py`).

Training: evaluate domain-randomization robustness with a few samples + PCE.

## Verification and measurement
Unit tests, a GMM sample verification example.

## Anti-patterns
- Per-sample Python loop evaluation (the first sample is evaluated 3 times).
- Normal equations + explicit matrix inverse.

## Sources
- https://github.com/nasa/UQPCE/blob/33b6435578e7f2fc4e2cc49c186ccf19a3a9616d/uqpce/pce/_helpers.py
- https://github.com/nasa/UQPCE/blob/33b6435578e7f2fc4e2cc49c186ccf19a3a9616d/uqpce/mdao/coeffcomp.py
- https://github.com/nasa/UQPCE/blob/33b6435578e7f2fc4e2cc49c186ccf19a3a9616d/uqpce/pce/stats/model.py
