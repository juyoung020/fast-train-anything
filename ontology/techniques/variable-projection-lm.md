# Exponential fitting via variable projection (VarPro) + Levenberg-Marquardt (`variable-projection-lm`)

- Category: `gradient-based`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Exponential fitting with variable projection (VarPro) + Levenberg-Marquardt

## Cases

### [PyDMD/PyDMD](../../analyses/PyDMD__PyDMD.md)

- Evidence: [pydmd/bopdmd.py · _variable_projection (init_lambda, lamup, maxiter=30, tol=1e-6, eps_stall)](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/bopdmd.py)
- Use in training: For system identification mixing linear coefficients and nonlinear parameters, eliminate the linear part in closed form and optimize only the nonlinear part.
- Pitfalls: Larger lambda is closer to gradient descent. Early termination on stall detection (eps_stall)

