# SLSQP (gradient) then Nelder-Mead (penalty) polish from that solution (`two-stage-gradient-then-simplex`)

- Category: `algo-selection`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Refine from the SLSQP (gradient) solution with Nelder-Mead (penalty)

## Cases

### [nasa/MXMCPy](../../analyses/nasa__MXMCPy.md)

- Evidence: [mxmc/util/generic_numerical_optimization.py · perform_slsqp_then_nelder_mead](https://github.com/nasa/MXMCPy/blob/5b5d0d74106f8701d951d00aa64a8b06d0dc8666/mxmc/util/generic_numerical_optimization.py)
- Use in training: When a gradient method wobbles at a constraint boundary, finish with a gradient-free simplex method warm-started from that solution.

```
slsqp_result = _slsqp(bounds, constraints, initial_guess, obj_func_and_grad)
if slsqp_constr_violated: nm_initial_guess = initial_guess
else: nm_initial_guess = slsqp_result.x
nm_x = perform_nelder_mead(bounds, constraints, nm_initial_guess, obj_func)
```

