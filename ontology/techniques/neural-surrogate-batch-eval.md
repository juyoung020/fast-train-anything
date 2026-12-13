# Batch evaluation of the NeuralFoil surrogate over (alpha, Re) (`neural-surrogate-batch-eval`)

- Category: `model-reduction`
- Bottleneck: `preprocessing-cost`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Broadcast-flatten (alpha, Re, n_crit, xtr) arrays into one batched NeuralFoil surrogate call and memoize UIUC .dat parsing with lru_cache

## Cases

### [byuflowlab/flightlab](../../analyses/byuflowlab__flightlab.md)

- Evidence: [flightlab/foil.py · aero](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/foil.py), [flightlab/foil.py · _load_file](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/foil.py)
- Use in training: Batch-evaluate airfoil aero polars with a vectorized neural surrogate instead of XFOIL and cache file-parsing I/O to remove preprocessing cost.
- Pitfalls: NeuralFoil weights may change between package versions, so pin neuralfoil>=0.3,<0.4 in pyproject.toml and pin reference values in tests

```
alpha_b, Re_b, mach_b, nc_b, xu_b, xl_b = np.broadcast_arrays(...)
raw = nf.get_aero_from_coordinates(coordinates=sec.coordinates, alpha=np.atleast_1d(alpha_b).ravel(), ...)
```

