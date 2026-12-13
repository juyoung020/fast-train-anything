# Feed measured time, registers, and spills of the previous candidate back into the autotune candidate generator (`autotune-runtime-feedback`)

- Category: `codegen`
- Bottleneck: `low-occupancy`, `register-pressure`
- Repositories: 1

Also known as: Feed the previous candidate's measured time, registers and spills back into the auto-tuning candidate generator

## Cases

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- Evidence: [pyfr/backends/cuda/gimmik.py · CUDAGiMMiKKernels._mul (kgen.send(kdata))](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/cuda/gimmik.py)
- Use in training: Make kernel auto-tuning a generator that takes measurement results to pick the next candidate instead of a random grid
- Pitfalls: Tuning time is limited by the candidate cap (gimmik-nkerns default 10) and repeats (gimmik-nbench default 5)

```
src, meta = kgen.send(kdata)
...
if kern.local_mem and not kern.shared_mem:
    kern.set_shared_size(carveout=0)
```

