# Vectorize ODE components over num_nodes, evaluating all collocation points in one call; diagonal Jacobian declared with rows=cols=arange (`vectorized-ode-all-nodes`)

- Category: `vectorization`
- Bottleneck: `python-overhead`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Vectorize the ODE component along the num_nodes axis - evaluated in one call at all collocation points, diagonal Jacobian declared with rows=cols=arange

## Cases

### [OpenMDAO/dymos](../../analyses/OpenMDAO__dymos.md)

- Evidence: [dymos/examples/brachistochrone/brachistochrone_ode.py · setup (num_nodes, declare_partials(rows=arange, cols=arange))](https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/dymos/examples/brachistochrone/brachistochrone_ode.py)
- Use in training: Vectorize trajectory optimization and environment models along the time axis for one Python call, with the Jacobian as diagonal sparse.
- Pitfalls: Diagonal sparsity holds only if there is no coupling between nodes.

```
arange = np.arange(self.options['num_nodes'])
self.declare_partials(of='vdot', wrt='theta', rows=arange, cols=arange)
```

