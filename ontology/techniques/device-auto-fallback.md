# One CUDA module: GPU if present, OpenMP CPU if absent or too old (`device-auto-fallback`)

- Category: `multi-device`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: One CUDA module - GPU if present, OpenMP CPU if absent or old

## Cases

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- Evidence: [CHANGELOG.md · 15.6.0 - single CUDA-enabled module; gpu_available() False for old architectures](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md), [tests/test_system_cpu_fallback.py · test_system_cpu_fallback](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/tests/test_system_cpu_fallback.py)
- Effect: claim: CPU path of GPU build 64.9 s -> 0.64 s (OpenMP added); source: CHANGELOG.md; conditions: Same scene, CPU-only build 3.1 s
- Use in training: Let the same environment code run on both GPU and CPU but with the CPU path also parallel and using standard math functions
- Pitfalls: The GPU build's host code called the CUDA host-side sin/cos, making the CPU path slow (1.2-1.4x better in 15.6.0)
- Pitfalls: Static cudart linking lets it import even on machines without the CUDA toolkit

