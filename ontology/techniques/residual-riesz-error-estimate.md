# Offline error estimate by projecting residuals onto a reduced space (ResidualReductor) (`residual-riesz-error-estimate`)

- Category: `model-reduction`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Offline error estimation by projecting the residual onto the reduced space (ResidualReductor)

## Cases

### [pymor/pymor](../../analyses/pymor__pymor.md)

- Evidence: [src/pymor/reductors/residual.py · ResidualReductor.reduce](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/reductors/residual.py)
- Use in training: Compute surrogate confidence bounds without full solutions to decide whether to use the surrogate during RL.
- Pitfalls: riesz_representatives needs application of the inverse inner-product operator

