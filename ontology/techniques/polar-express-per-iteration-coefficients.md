# Registry of Newton-Schulz coefficient sets (quintic (`polar-express-per-iteration-coefficients`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`
- Repositories: 2

Also known as: A different optimal polynomial coefficient per iteration (Polar Express) for more accurate orthogonalization at the same iteration count / Newton-Schulz coefficient set registry (quintic, polar_express, cans, aol, deepseekv4) and iteration modes (cycle, repeat_last)

## Cases

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- Evidence: [emerging_optimizers/orthogonalized_optimizers/muon_utils.py · get_coefficient_iterator](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/orthogonalized_optimizers/muon_utils.py), [emerging_optimizers/orthogonalized_optimizers/muon_utils.py · _COEFFICIENT_SETS](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/orthogonalized_optimizers/muon_utils.py)
- Use in training: Experiment with the orthogonalization quality/iteration count trade-off through coefficient choice alone.
- Pitfalls: PolarExpress's 1.01^degree division is already folded into the coefficients - do not divide again
- Pitfalls: cubic5 is a fixed 5 steps - error if steps differs

### [microsoft/dion](../../analyses/microsoft__dion.md)

- Evidence: [dion/polar_express.py · polar_express](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/polar_express.py), [dion/newton_schulz_triton.py · zeropower_via_newtonschulz5](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/newton_schulz_triton.py)
- Use in training: In Muon-family optimizers, raise orthogonalization quality without more NS iterations, or cut iterations at the same quality.
- Pitfalls: A safety factor of 1.02 is baked into the coefficients - the same 1.02 must be used in the norm normalization
- Pitfalls: For tall matrices, multiply on the right with Xᵀ X instead of transposing - removes the transpose copy

```
_POLAR_EXPRESS_COEFFS = [(8.1566, -22.4833, 15.8788), (4.0429, -2.8089, 0.5000), ...]
X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + epsilon)
if is_tall:   A = X.mT @ X; B = b*A + c*(A@A); X = a*X + X @ B
else:         A = X @ X.mT; B = b*A + c*(A@A); X = a*X + B @ X
```

