# Turn the whole interval into algebraic equations with Chebyshev differentiation and integration matrices (`pseudospectral-mission-discretization`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `iteration-count`
- Repositories: 1

Also known as: Turn a whole segment into algebraic equations with Chebyshev differentiation/integration matrices

## Cases

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- Evidence: [RCAIDE/Library/Methods/Utilities/Chebyshev/chebyshev_data.py · chebyshev_data](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Utilities/Chebyshev/chebyshev_data.py), [RCAIDE/Framework/Mission/Common/Numerics.py · Numerics.__defaults__](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Framework/Mission/Common/Numerics.py)
- Use in training: Solve trajectory/mission-level reference solutions (demo data, reward baselines) at once with matrix products D*f, I*f instead of time integration
- Pitfalls: Default 16 control points, fixed order — long or discontinuous segments need higher order

```
x = 0.5*(1 - np.cos(np.pi*np.arange(0,N)/(N-1)))
...
D = D - np.diag( np.sum( D.T, axis=0 ) );
if integration:
    I = np.linalg.inv(D[1:,1:]);
```

