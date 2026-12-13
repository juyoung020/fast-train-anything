# Linear-time CMA with diagonal (sep-CMA) or low-rank (VD/VkD) covariance (`separable-lowrank-covariance`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Linear time via diagonal (sep-CMA) and low-rank (VD/VkD) covariance

## Cases

### [CMA-ES/pycma](../../analyses/CMA-ES__pycma.md)

- Evidence: [cma/options_parameters.py · CMA_diagonal='0*100*N/popsize**0.5'](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/options_parameters.py), [cma/restricted_gaussian_sampler.py · GaussVkDSampler](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/restricted_gaussian_sampler.py)
- Use in training: For ES over neural network weights with n in the thousands to tens of thousands, diagonal or rank-k covariance makes memory/time linear.
- Pitfalls: Diagonal mode slows down on strongly correlated problems (rotated ellipsoid). Using diagonal only for the first N generations is a compromise

```
class GaussVkDSampler(...):
    """O(N*k^2 + k^3) Time/Space Variant of CMA-ES with C = D * (I + V * V^T) * D"""
```

