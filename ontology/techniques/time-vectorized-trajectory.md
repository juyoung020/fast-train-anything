# Compute all time nodes as one vector (num_nodes array + integration matrix instead of a time loop) (`time-vectorized-trajectory`)

- Category: `vectorization`
- Bottleneck: `algorithmic-complexity`, `python-overhead`
- Repositories: 1

Also known as: Compute all nodes on the time axis simultaneously as one vector (num_nodes array + integration matrix instead of a time loop)

## Cases

### [mdolab/openconcept](../../analyses/mdolab__openconcept.md)

- Evidence: [openconcept/mission/phases.py · Integrator(num_nodes=nn, method="simpson")](https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/mission/phases.py), [openconcept/utilities/math/integrals.py · simpson_cache_matrix, bdf3_cache_matrix](https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/utilities/math/integrals.py)
- Use in training: In trajectory optimization and system identification, replace the time loop with a single matrix product to batch and differentiate at once
- Pitfalls: State depends on the integration result, so everything must be solved simultaneously with Newton (implicit coupling)
- Pitfalls: Simpson needs an odd number of nodes

```
jacmat_data = np.tile(np.array([5, 8, -1, -1, 8, 5]) / 12, (n - 1) // 2)
ia = sp.linalg.inv(a)
c = ia.dot(b)   # cumulative integral = constant sparse matrix tri_mat @ dqdt
```

