# Cache sparse Jacobians (JT) per point set, invalidate only on design-variable change; backprop multiple objectives in one matmul (`cached-sparse-total-jacobian`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Cache the sparse Jacobian (JT) per point set, invalidate only when design variables change, and do backprop for several objectives with one matrix product

## Cases

### [mdolab/pygeo](../../analyses/mdolab__pygeo.md)

- Evidence: [pygeo/parameterization/DVGeo.py · DVGeo.totalSensitivity, computeTotalJacobian, zeroJacobians](https://github.com/mdolab/pygeo/blob/c3dc89f78add0aa040e6647512a164c0c91076c3/pygeo/parameterization/DVGeo.py)
- Use in training: Cache the unchanging chained Jacobian in shape/parameter optimization loops and batch per-objective VJPs
- Pitfalls: docstring: with many functions, passing them bundled at once is faster (N in bulk)
- Pitfalls: JT must be set to None when design variables are set - forgetting gives stale sensitivities

```
self.computeTotalJacobian(ptSetName, config=config)
dIdx_local = dIdpt.reshape(N, -1) @ self.JT[ptSetName].T
if comm: dIdx = comm.allreduce(dIdx_local, op=MPI.SUM)
```

