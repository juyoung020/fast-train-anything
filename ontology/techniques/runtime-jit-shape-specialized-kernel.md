# Bake shape/block constants without install-time compilation; runtime JIT (NVCC/NVRTC) compile then cache (`runtime-jit-shape-specialized-kernel`)

- Category: `jit-compilation`
- Bottleneck: `developer-time`, `instruction-throughput`, `recompilation`, `register-pressure`
- Repositories: 3

Also known as: @tilelang.jit specializes the kernel on first-call shapes and constant arguments / JIT compilation per head dim/dtype + per-architecture prebuilt cubin/jit-cache wheels / No install-time compilation; runtime JIT (NVCC/NVRTC) with baked shape/block constants, then cached

## Cases

### [deepseek-ai/DeepGEMM](../../analyses/deepseek-ai__DeepGEMM.md)

- Evidence: [csrc/runtime/jit.hpp · JIT runtime (nvcc_flags)](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/runtime/jit.hpp), [csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp · kernel template instantiation](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp)
- Use in training: For GEMMs with fixed N and K where only M varies, fully unroll loops in JIT kernels with N, K and block baked as constants
- Pitfalls: First-call compile latency — warmup needed before training starts
- Pitfalls: Since NVCC 12.9 the compiler does FFMA interleaving, so the earlier SASS post-processing optimization was removed (README 2025.07.20)

### [flashinfer-ai/flashinfer](../../analyses/flashinfer-ai__flashinfer.md)

- Evidence: [README.md · flashinfer-jit-cache / flashinfer download-kernels](https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/README.md)
- Use in training: Prebuild per-shape kernels and deploy to the training cluster to remove first-step compile latency
- Pitfalls: Kernel wheel version must exactly match the main package, otherwise it is ignored and falls back to JIT (README)

### [tile-ai/tilelang](../../analyses/tile-ai__tilelang.md)

- Evidence: [README.md · @tilelang.jit](https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/README.md)
- Use in training: Fits fixed-shape training loops
- Pitfalls: Recompilation cost if shapes change often

