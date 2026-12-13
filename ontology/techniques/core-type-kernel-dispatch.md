# Select a different GEMM microkernel and packing per ARM core type detected at runtime (A53, A35, A73) (`core-type-kernel-dispatch`)

- Category: `simd-intrinsics`
- Bottleneck: `instruction-throughput`, `register-pressure`
- Repositories: 1

Also known as: Choose a different GEMM microkernel and packing per ARM core type (A53, A35, A73) detected at runtime

## Cases

### [PaddlePaddle/Paddle-Lite](../../analyses/PaddlePaddle__Paddle-Lite.md)

- Evidence: [lite/backends/arm/math/packed_sgemm.cc · prepackA / sgemm_prepack (ctx->arch())](https://github.com/PaddlePaddle/Paddle-Lite/blob/8c07d68f8508b722b903f366dc6a84efb2e086ef/lite/backends/arm/math/packed_sgemm.cc)
- Use in training: Split CPU kernels by core microarchitecture and fall back to a conservative version when detection fails
- Pitfalls: Comment on a case where wrong core detection crashed in long runs (has_a53_valid) - fall back to a safe default kernel when detection fails
- Pitfalls: On big.LITTLE, if a thread migrates to another core the selected kernel is not optimal for that core (inferred)

```
if (ctx->arch() == kA73 || ctx->arch() == kA35 || mmax <= 4) {
    prepackA_4x8(out, in, alpha, ldin, m0, mmax, k0, kmax);
} else if (ctx->arch() == kA53) {
    sgemm_prepacked_8x12_a53(is_transB, ...);
} else if (ctx->arch() == kA53 && ctx->has_a53_valid()) {  // fix xiaodu run crash in long time
    sgemm_prepacked_6x8_a53(...);
```

