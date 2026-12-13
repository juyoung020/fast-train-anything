# numpy/CasADi dual-backend dispatch: one physics code for numeric and symbolic use (`dual-backend-dispatch`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`, `developer-time`, `python-overhead`
- Repositories: 2

Also known as: One physics code for both numeric and symbolic use via numpy/CasADi dual-backend dispatch / Scan implementation choice: Pallas / associative / linear native

## Cases

### [google-deepmind/recurrentgemma](../../analyses/google-deepmind__recurrentgemma.md)

- Evidence: [recurrentgemma/jax/scan.py · ScanType](https://github.com/google-deepmind/recurrentgemma/blob/2efa84dac0e68e63547a27a18fa943c98f1c312e/recurrentgemma/jax/scan.py)
- Use in training: Pick the best scan per device

### [peterdsharpe/AeroSandbox](../../analyses/peterdsharpe__AeroSandbox.md)

- Evidence: [aerosandbox/numpy/determine_type.py · is_casadi_type](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/numpy/determine_type.py), [aerosandbox/numpy/arithmetic_monadic.py · sum/mean (if not is_casadi_type(x) → _onp.sum)](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/numpy/arithmetic_monadic.py)
- Use in training: Writing environment dynamics to run on any of numpy, JAX and CasADi lets rollouts (numeric) and trajectory optimization (symbolic differentiation) share the same code.
- Pitfalls: Python branches (if x > 0) are impossible on the symbolic path - np.where-style code is forced

