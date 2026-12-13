# Register cap sweep (`register-cap-sweep`)

- Category: `registers-occupancy`
- Bottleneck: `low-occupancy`, `register-pressure`
- Repositories: 2

Also known as: Specify launch_bounds, cuda_max_registers (__maxnreg__) and permission for shared-memory spilling with kernel decorators / Sweep max registers 255→96, occupancy 17→42 %, throughput +24 %

## Cases

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- Evidence: [warp/_src/context.py · kernel (launch_bounds, cuda_max_registers, enable_cuda_smem_spilling)](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/_src/context.py)
- Use in training: Sweep the register cap per kernel to find the occupancy/spill balance point
- Pitfalls: smem spilling is ignored for kernels using dynamic shared memory; recommended to use together with launch_bounds

```
@wp.kernel(cuda_max_registers=64)          # CUDA 12.4+
@wp.kernel(enable_cuda_smem_spilling=True)  # CUDA 13+, spill registers to shared memory
```

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- Evidence: [cuda_fdm/tests/profile_regcap.py · regcap sweep](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/tests/profile_regcap.py), [cuda_fdm/tests/cuda_rt.py · CU_JIT_MAX_REGISTERS](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/tests/cuda_rt.py)
- Effect: claim: +24% throughput, occupancy 17% -> 42%; source: cuda_fdm/tests/profile_regcap.py; conditions: RTX 3070 Ti, FP64
- Use in training: For large physics kernels sweep the register cap to find the occupancy/spill balance.
- Pitfalls: going too low slows down again from spills; find the peak by sweeping

