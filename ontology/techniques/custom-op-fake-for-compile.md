# Wrap external CUDA kernels with torch.library.custom_op + register_fake to use them without torch.compile graph breaks (`custom-op-fake-for-compile`)

- Category: `jit-compilation`
- Bottleneck: `python-overhead`, `recompilation`
- Repositories: 1

## Cases

### [facebookresearch/lingua](../../analyses/facebookresearch__lingua.md)

- Evidence: [apps/fastRNN/component/compilable_scan.py · scan_fwd / _scan_fwd_fake](https://github.com/facebookresearch/lingua/blob/437d680e521873bb5971067148a69587790da853/apps/fastRNN/component/compilable_scan.py)
- Use in training: When putting hand-written kernels (scan, collision, etc.) into a compiled training step.
- Pitfalls: If the fake function's output shape/dtype differs from the real one, compiled results are wrong

```
@torch.library.custom_op("scan::scan_fwd", mutates_args=(), device_types="cuda")
@scan_fwd.register_fake
```

