# Reduce PCE terms with stepwise regression, backward elimination (alpha_out 0.15), best subset to curb overfitting and sample count (`stepwise-term-selection`)

- Category: `model-reduction`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Reduce the number of PCE terms with stepwise regression, backward elimination (alpha_out 0.15) and best subset to cut overfitting and sample count

## Cases

### [nasa/UQPCE](../../analyses/nasa__UQPCE.md)

- Evidence: [uqpce/pce/stats/model.py · stepwise_regression / backward_elimination / best_subset](https://github.com/nasa/UQPCE/blob/33b6435578e7f2fc4e2cc49c186ccf19a3a9616d/uqpce/pce/stats/model.py)
- Use in training: Reduce surrogate feature and basis selection by statistical tests to lower the number of sim samples needed
- Pitfalls: Calls solve_coeffs again for every candidate (repeated normal equations)

