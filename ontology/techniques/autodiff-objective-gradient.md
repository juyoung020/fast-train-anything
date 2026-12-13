# Differentiate estimator variance with torch autograd to supply jac to SLSQP (`autodiff-objective-gradient`)

- Category: `differentiation`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Differentiate the estimator variance with torch autograd and supply jac to SLSQP

## Cases

### [nasa/MXMCPy](../../analyses/nasa__MXMCPy.md)

- Evidence: [mxmc/optimizers/approximate_control_variates/acv_optimizer.py · ACVOptimizer._compute_objective_function (variance.backward())](https://github.com/nasa/MXMCPy/blob/5b5d0d74106f8701d951d00aa64a8b06d0dc8666/mxmc/optimizers/approximate_control_variates/acv_optimizer.py)
- Use in training: Even for small design-optimization problems, writing the objective as autograd tensors gives exact gradients without finite differences.
- Pitfalls: Replace with a 9e99·|r|^2 penalty on constraint violation

