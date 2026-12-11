# 실행 시 감지한 ARM 코어 종류(A53·A35·A73)마다 다른 GEMM 마이크로커널·패킹 선택 (`core-type-kernel-dispatch`)

- 분류: `simd-intrinsics`
- 병목: `instruction-throughput`, `register-pressure`
- 사용 저장소: 1개

## 사례

### [PaddlePaddle/Paddle-Lite](../../analyses/PaddlePaddle__Paddle-Lite.md)

- 근거: [lite/backends/arm/math/packed_sgemm.cc · prepackA / sgemm_prepack (ctx->arch())](https://github.com/PaddlePaddle/Paddle-Lite/blob/8c07d68f8508b722b903f366dc6a84efb2e086ef/lite/backends/arm/math/packed_sgemm.cc)
- 학습에 쓰는 법: CPU 커널을 코어 마이크로아키텍처별로 나누고 감지 실패 시 보수적 판으로 폴백
- 함정: 코어 감지가 틀리면 장시간 실행에서 충돌한 사례 주석(has_a53_valid) — 감지 실패 시 안전한 기본 커널로
- 함정: big.LITTLE 에서 스레드가 다른 코어로 옮겨지면 선택한 커널이 그 코어에 최적이 아님(추정)

```
if (ctx->arch() == kA73 || ctx->arch() == kA35 || mmax <= 4) {
    prepackA_4x8(out, in, alpha, ldin, m0, mmax, k0, kmax);
} else if (ctx->arch() == kA53) {
    sgemm_prepacked_8x12_a53(is_transB, ...);
} else if (ctx->arch() == kA53 && ctx->has_a53_valid()) {  // fix xiaodu run crash in long time
    sgemm_prepacked_6x8_a53(...);
```

