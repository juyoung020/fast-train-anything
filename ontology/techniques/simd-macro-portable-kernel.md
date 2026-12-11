# SIMD_LOAD/FMA/SQRT 매크로를 AVX512·AVX256·NEON별로 정의하고 span(1/4/8) 언롤 템플릿 + 꼬리는 좁은 span으로 내려가는 CPU 옵티마이저 (`simd-macro-portable-kernel`)

- 분류: `simd-intrinsics`
- 병목: `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [deepspeedai/DeepSpeed](../../analyses/deepspeedai__DeepSpeed.md)

- 근거: [csrc/includes/simd.h · SIMD_FMA / SIMD_WIDTH / ROUND_DOWN](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/includes/simd.h), [csrc/includes/cpu_adam.h · Adam_Optimizer::Step_AVX<span> / Step_SVE / Step_RVV](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/includes/cpu_adam.h), [csrc/adam/cpu_adam_impl.cpp · Step_8 → Step_4 → Step_1](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/adam/cpu_adam_impl.cpp)
- 학습에 쓰는 법: 옵티마이저를 CPU로 오프로드할 때 AVX512/NEON 융합 Adam이어야 GPU 계산과 시간이 맞는다.
- 함정: TILE=128M 원소 타일로 OpenMP 병렬 구간을 나눈다.
- 함정: BF16 변환은 정수 시프트·반올림 바이어스(0x7fff+lsb)·NaN 마스크로 직접 구현.

```
new_rounded_size = ROUND_DOWN(_param_size, SIMD_WIDTH * span);
for (size_t t = 0; t < new_rounded_size; t += TILE) {
#pragma omp parallel for if (parallel)
  for (size_t i = t; i < offset; i += SIMD_WIDTH * span) {
    simd_load<span>(grad_4, grads + i);
    simd_fma<span>(momentum_4, grad_4, betta1_minus1_4, momentum_4);
    simd_sqrt<span>(grad_4, variance_4);
```

