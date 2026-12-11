# 합성곱을 im2col 복사 없이 '입력 픽셀 포인터 배열' 로 GEMM(igemm) 에 공급, 패딩 위치는 zero 버퍼 포인터 (`indirection-buffer-conv`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 2개

다른 이름: GemmHybridIndirect — 합성곱 입력을 간접 포인터로 받아 im2col 없이 hybrid GEMM / 합성곱을 im2col 복사 없이 '입력 픽셀 포인터 배열' 로 GEMM(igemm) 에 공급, 패딩 위치는 zero 버퍼 포인터

## 사례

### [ARM-software/ComputeLibrary](../../analyses/ARM-software__ComputeLibrary.md)

- 근거: [src/core/NEON/kernels/arm_gemm/gemm_hybrid_indirect.hpp · GemmHybridIndirect](https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/gemm_hybrid_indirect.hpp)
- 학습에 쓰는 법: CPU 합성곱 인코더

### [google/XNNPACK](../../analyses/google__XNNPACK.md)

- 근거: [src/indirection.c · xnn_indirection_init_conv2d](https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/indirection.c)
- 학습에 쓰는 법: CPU 이미지 관측 인코더의 합성곱에서 im2col 메모리·복사 제거
- 함정: 입력 버퍼 주소·크기가 바뀌면 간접 버퍼 재생성

```
indirection_buffer[index] = (const void*)
  ((uintptr_t) input + (input_y * input_width + input_x) * input_pixel_stride);
...
indirection_buffer[index] = zero_buffer;
```

