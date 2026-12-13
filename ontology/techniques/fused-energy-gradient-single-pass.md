# Energy and gradient together from squared distance (no sqrt) (`fused-energy-gradient-single-pass`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`, `memory-roundtrip`
- Repositories: 1

Also known as: Compute energy and gradient at once from squared distances (removing sqrt)

## Cases

### [the-dual-space/pysampling](../../analyses/the-dual-space__pysampling.md)

- Evidence: [src/pysampling/algorithms/riesz.py · riesz_energy_and_grad](https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/riesz.py)
- Use in training: For objectives you can differentiate by hand, compute the objective and gradient together from shared intermediates (squared distances) to remove a second pass.
- Pitfalls: Setting the diagonal to inf makes the negative power 0 and removes the self-pair mask branch - setting it to 0 explodes to inf

```
d2 = np.einsum("ijk,ijk->ij", diff, diff)  # (n, n) squared distances
np.fill_diagonal(d2, np.inf)
w = d2 ** (-s / 2.0 - 1.0)  # D2^(-s/2-1); diagonal -> 0
energy = 0.5 * np.sum(d2 ** (-s / 2.0))
grad = -s * np.einsum("ijk,ij->ik", diff, w)
```

