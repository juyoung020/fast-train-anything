# Stack compatible multi-Reynolds polars into one (N_re*N_alpha, 25) matrix for a single GEMM batched inference, then slice out (`multi-re-vectorized-surrogate-batch`)

- Category: `vectorization`
- Bottleneck: `memory-bandwidth`, `python-overhead`
- Repositories: 1

Also known as: Stack compatible multi-Reynolds polars into one (N_re*N_alpha, 25) matrix, run a single batched GEMM inference, then slice results back

## Cases

### [jxjo/AirfoilEditor](../../analyses/jxjo__AirfoilEditor.md)

- Evidence: [airfoileditor/model/nf_driver.py · Neuralfoil_Evaluator.get_polar_data_sets](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/nf_driver.py), [airfoileditor/model/nf_driver.py · Neuralfoil_Evaluator.t1_batch_key](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/nf_driver.py)
- Use in training: Flatten sweeps over many conditions (Re, Mach, AoA, etc.) into a single matmul batch instead of Python loops to maximize BLAS utilization.
- Pitfalls: If settings other than Reynolds number (ncrit, flaps, transition location, etc.) differ, batch groups must be split by t1_batch_key

```
alpha_batch = np.tile(alpha_arr, len(metas))
re_batch = np.repeat(re_values, n_points)
predict = get_aero_from_kulfan_parameters(..., alpha=alpha_batch, Re=re_batch, ...)
```

