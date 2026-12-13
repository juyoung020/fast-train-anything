# Build PTX once and only vary driver JIT options (CU_JIT_MAX_REGISTERS) to load modules per register cap (`ptx-once-driver-jit-regcap`)

- Category: `jit-compilation`
- Bottleneck: `developer-time`, `recompilation`
- Repositories: 1

Also known as: Build PTX once and only change the driver JIT option (CU_JIT_MAX_REGISTERS) to load modules per register cap

## Cases

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- Evidence: [cuda_fdm/tests/cuda_rt.py · cuModuleLoadDataEx + CU_JIT_MAX_REGISTERS](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/tests/cuda_rt.py)
- Use in training: Run register-cap/occupancy sweeps quickly without NVRTC recompiling for each value.
- Pitfalls: inferred: driver JIT is only the PTX→SASS stage, so shorter than NVRTC recompilation

