# PCE surrogate instead of expensive analysis: least-squares orthogonal polynomial fit, mean (0th coefficient), variance and Sobol indices from coefficients (`polynomial-chaos-surrogate`)

- Category: `model-reduction`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: A PCE surrogate instead of costly analysis - fit an orthogonal polynomial basis to sample responses by least squares and compute the mean (0th coefficient), variance and Sobol indices directly from the coefficients

## Cases

### [nasa/UQPCE](../../analyses/nasa__UQPCE.md)

- Evidence: [uqpce/pce/_helpers.py · solve_coeffs / calc_sobols](https://github.com/nasa/UQPCE/blob/33b6435578e7f2fc4e2cc49c186ccf19a3a9616d/uqpce/pce/_helpers.py), [uqpce/mdao/coeffcomp.py · CoefficientsComp.compute (mean = matrix_coeffs[0])](https://github.com/nasa/UQPCE/blob/33b6435578e7f2fc4e2cc49c186ccf19a3a9616d/uqpce/mdao/coeffcomp.py)
- Use in training: Estimate performance statistics over domain-randomization parameters with a few samples + PCE instead of Monte Carlo (cutting policy-robustness evaluation cost)
- Pitfalls: Solving the normal equations (XᵀX) squares the condition number - the code only warns above condition number 20

```
basis_transform = np.dot(var_basis_T, var_basis)
matrix_coeffs = solve(basis_transform, np.dot(var_basis_T, responses))
```

