# peterdsharpe/AeroSandbox

- Commit `edad83dd`, Python (CasADi), MIT, 1.4k stars. An aircraft design optimization framework.
- relevance: partial: practical tips for differentiable physics + solving large sparse NLPs.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| "design problems with tens of thousands of decision variables solve in seconds on a laptop" | README.md | Qualitative, no benchmark |

## Techniques
| id | Location | Key point |
|---|---|---|
| `dual-backend-dispatch` | `numpy/determine_type.py`, `numpy/arithmetic_monadic.py` | CasADi if `is_casadi_type`, otherwise numpy |
| `variable-scale-log-transform` | `optimization/opti.py::variable` | `var = scale*x`, log transform `exp(log_scale*x)` |
| `freeze-variables-as-parameters` | `Opti(variable_categories_to_freeze, freeze_style)` | Freeze categories as parameters, load values from a cache file |
| `param-sweep-warm-start` | `Opti.solve_sweep` | Start the next solve from the previous solution (serial) |
| `smooth-surrogate-functions` | `numpy/surrogate_model_tools.py::softmax` | Control smoothness with hardness |
| `ipopt-options-tuning` | `Opti.solve` | `mu_strategy=adaptive`, `fast_step_computation`, jit/expand |

```python
if not log_transform:
    var = scale * super().variable(n_vars)
else:
    log_scale = scale / init_guess
    log_var = log_scale * super().variable(n_vars)
    var = np.exp(log_var)
```

## Verification
- pytest per module. No performance benchmarks.

## Anti-patterns
- The jit/expand options are "TODO document, add unit tests".

## Use in training
- Make environment code backend neutral, make reward max/clip smooth, and use log space for large-scale parameters.

## Sources
- https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/optimization/opti.py
- https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/numpy/determine_type.py
- https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/numpy/surrogate_model_tools.py
- https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/README.md
