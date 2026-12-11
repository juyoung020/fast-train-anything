# 연산자마다 순수 C·DSP·MVE(·SME) 판을 두고 컴파일/실행 시 ISA 기능으로 선택 (`isa-feature-tiered-kernels`)

- 분류: `simd-intrinsics`
- 병목: `developer-time`, `instruction-throughput`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ARM-software/CMSIS-NN](../../analyses/ARM-software__CMSIS-NN.md)

- 근거: [README.md · Current Operator Support](https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/README.md), [Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c · #if defined(ARM_MATH_MVEI) / #elif defined(ARM_MATH_DSP)](https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c)
- 학습에 쓰는 법: CPU 커널을 스칼라 기준판 + SIMD 판으로 두고 같은 테스트로 대조
- 함정: 판마다 결과가 비트 동일해야 함 — 세 판 모두 같은 참조로 테스트

```
#if defined(ARM_MATH_MVEI)
    ... vector path
#elif defined(ARM_MATH_DSP)
    ... SMLAD path
#else
    ... pure C
```

