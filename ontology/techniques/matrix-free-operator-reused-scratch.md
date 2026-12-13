# Cython matvec wrapped as LinearOperator instead of a sparse matrix; face scratch reused, output freshly allocated (`matrix-free-operator-reused-scratch`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `memory-capacity`
- Repositories: 1

Also known as: Wrap the Cython matvec as a LinearOperator instead of a sparse matrix to save memory, reusing face scratch but allocating the output fresh each time

## Cases

### [nasa/puma](../../analyses/nasa__puma.md)

- Evidence: [python/pumapy/physics_models/finite_volume/isotropic_conductivity.py · IsotropicConductivity.setup_cond_matrices](https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/python/pumapy/physics_models/finite_volume/isotropic_conductivity.py)
- Use in training: Solve large-grid linear systems (pressure, diffusion) with a stencil matvec without building the matrix, but check whether the iterative method keeps the previous product result and decide the scope of buffer reuse.
- Pitfalls: Reusing the output buffer too makes BiCGSTAB re-read the previous product and give wrong results

```
hy, hz = np.empty(self.len_x), np.empty(self.len_xy)  # face scratch, reused by every product
# a fresh output per product: bicgstab still reads an iteration's first product after the second
def matvec(x):
    y = np.empty(n)
    matvec_cy(np.ascontiguousarray(x, dtype=float).ravel(), y, cond, fixed, hy, hz, side_bc, plates)
    return y
```

