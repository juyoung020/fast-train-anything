# X-Z plane mirror symmetry (symmetric=True) halves panel count for longitudinal analysis: 4x cheaper AIC assembly, 8x cheaper LU (`mirror-symmetry-panel-halving`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: X-Z plane symmetric mirroring (symmetric=True) halves panel count for longitudinal analysis, cutting AIC assembly 4x and LU factorization 8x

## Cases

### [byuflowlab/flightlab](../../analyses/byuflowlab__flightlab.md)

- Evidence: [flightlab/vlm/analyses.py · steady_analysis](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/analyses.py), [flightlab/vlm/induced.py · _ring_block](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/induced.py)
- Use in training: For longitudinal trim/optimization sweeps of symmetric geometry, halving DOF theoretically cuts dense linear-solve cost 8x.
- Pitfalls: With symmetry on, lateral-directional coefficients (CY, Cl, Cn and derivatives) cancel exactly to 0, so crosswind and roll/yaw analyses must use mirrored geometry with symmetric=False

```
if symmetric:
    a1 = P[:, None, :] - flipy(r11)[None, :, :]
    edges(a1, a2, a3, a4, reflected=True)
```

