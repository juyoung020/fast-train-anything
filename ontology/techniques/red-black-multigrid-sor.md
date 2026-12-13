# Red-black ordered SOR (2 kernels per color, in-place update) + multigrid from coarse grids, optimal relaxation factor per grid (`red-black-multigrid-sor`)

- Category: `integrator-solver`
- Bottleneck: `correctness-risk`, `iteration-count`
- Repositories: 1

Also known as: Red-black ordered SOR (2 kernels per color, in-place update) + multigrid from the coarse grid, per-grid optimal relaxation coefficients

## Cases

### [NVIDIA/physicsnemo](../../analyses/NVIDIA__physicsnemo.md)

- Evidence: [physicsnemo/datapipes/benchmarks/darcy.py · Darcy2D.generate_batch (omega = min(2/(1+sin(pi/(n+1))), max_omega))](https://github.com/NVIDIA/physicsnemo/blob/9e5d1e171a883940ba3cd512cabbf3abf559bac1/physicsnemo/datapipes/benchmarks/darcy.py)
- Use in training: Run Gauss-Seidel in GPU parallel - colors with no neighbor dependency update simultaneously
- Pitfalls: Samples are discarded on a divergence verdict (_DIVERGED_RESIDUAL)

```
omega = min(2.0 / (1.0 + np.sin(np.pi / (multigrid_dim[1] + 1))), max_omega)
```

