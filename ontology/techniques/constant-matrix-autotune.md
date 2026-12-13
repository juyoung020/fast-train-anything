# Autotune kernel candidates with baked-in constant matrices (`constant-matrix-autotune`)

- Category: `codegen`
- Bottleneck: `memory-bandwidth`, `register-pressure`
- Repositories: 1

Also known as: Measured auto-tuning (feedback type) of matmul candidates with constant operator matrices baked into the code

## Cases

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- Evidence: [pyfr/backends/cuda/gimmik.py · CUDAGiMMiKKernels._mul](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/cuda/gimmik.py)
- Use in training: For fixed matrices such as the first layer of a policy MLP and observation normalization, pick among value-baked kernel candidates by measurement
- Pitfalls: Matrices without a 'const' tag raise NotSuitableError -> fall back to cuBLASLt
- Pitfalls: During tuning, output buffers are saved and inputs filled with rand, wrapped in _bench_data so results are not contaminated
- Pitfalls: A new candidate replaces the current best only if it is at least ifac times faster (prevents measurement noise)

```
dt = self._benchmark(lambda stream: kern.exec_async(stream, params), nbench=self.nbench)
if best_kern is None or dt < ifac*best_kern[-1]:
    best_kern = (kern, mm, meta, bufs, dt)
kdata = {'runtime': dt, 'registers': kern.nreg,
         'local_mem': kern.local_mem, 'shared_mem': kern.shared_mem}
```

