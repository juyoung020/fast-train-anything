# Run the same algorithm code on NumPy/PyTorch/CuPy (CUDA) via Array API (array_api_compat) namespace dispatch (`array-api-backend-dispatch`)

- Category: `gpu-residency`
- Bottleneck: `compute-bound`, `developer-time`
- Repositories: 1

Also known as: Run the same algorithm code on NumPy/PyTorch/CuPy (CUDA) via Array API (array_api_compat) namespace dispatch, with NumPy-path overhead measured (-1.5%)

## Cases

### [wilsonrljr/sysidentpy](../../analyses/wilsonrljr__sysidentpy.md)

- Evidence: [sysidentpy/_lib/_array_api.py · get_namespace / _get_namespace_and_device / _lstsq(SVD fallback)](https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/sysidentpy/_lib/_array_api.py), [sysidentpy/_config.py · config_context(array_api_dispatch=...)](https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/sysidentpy/_config.py)
- Effect: claim: FROLS fit 25,000 samples PyTorch CUDA 37.9x, CuPy 30.2x, PyTorch CPU 1.61x; source: docs/en/user-guide/how-to/array-api-benchmark.md; conditions: RTX 3080 Ti, degree 4
- Use in training: Write auxiliary numerical code (system identification, regression, post-processing) with the Array API so it runs on the same device without copies when training tensors are on the GPU.
- Pitfalls: Small data (1,000) only reaches 3.6x - a gain only when matrix operations dominate
- Pitfalls: SciPy-dependent features force the NumPy namespace (_require_numpy_namespace)

