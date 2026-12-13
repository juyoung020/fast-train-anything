# Blend ML surrogate predictions with potential flow as high-fidelity solver initial guess (hybrid initialization) (`ml-warm-start-solver`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Blend ML surrogate prediction with potential flow as the initial field of a high-fidelity solver (hybrid initialization)

## Cases

### [NVIDIA/physicsnemo-cfd](../../analyses/NVIDIA__physicsnemo-cfd.md)

- Evidence: [physicsnemo/cfd/hybrid_initialization_tools/main.py · create_hybrid_initialization, from_field_a_k](https://github.com/NVIDIA/physicsnemo-cfd/blob/06846c9fbc08b8e82551841897b5294f7e5ef82d/physicsnemo/cfd/hybrid_initialization_tools/main.py)
- Effect: claim: Convergence much faster than the existing initialization (plot); source: workflows/hybrid_initialization_example/README.md; conditions: DoMINO + Potential (k-based hybrid)
- Use in training: Feed a learned approximate model's output as the initial value for an iterative solver (Newton, MPC, physics projection) to reduce iteration count.
- Pitfalls: ML only in the wake (large turbulent kinetic energy), potential elsewhere - the choice of blending function decides the result

```
k_lower_threshold = 1.5 * k_freestream; k_upper_threshold = 3 * k_freestream
weight = np.sin(np.pi/2 * np.clip((field_a_k - k_lower)/(k_upper - k_lower), 0, 1))**2
# result = a*weight + b*(1-weight)  (einsum 'i...,i->i...')
```

