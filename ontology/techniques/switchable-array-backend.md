# Compatibility function layer switching numpy/torch backend, device, dtype via config (`switchable-array-backend`)

- Category: `gpu-residency`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: A compatibility function layer that switches numpy/torch backend, device and dtype via config

## Cases

### [pgmpy/pgmpy](../../analyses/pgmpy__pgmpy.md)

- Evidence: [pgmpy/utils/compat_fns.py · copy / size](https://github.com/pgmpy/pgmpy/blob/7d66863a2a1ad3d8ba8e8181b6029f67b79bf0ca/pgmpy/utils/compat_fns.py)
- Use in training: Run the same algorithm code on CPU numpy and GPU torch to keep large factors on the GPU.

