# Convolution as GEMM (igemm) fed by an input-pixel pointer array instead of im2col copy; padding points to a zero buffer (`indirection-buffer-conv`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `memory-capacity`
- Repositories: 2

Also known as: Feed convolution to GEMM (igemm) as an 'array of input pixel pointers' without im2col copies; padding positions point to a zero buffer / GemmHybridIndirect - takes convolution input via indirect pointers for hybrid GEMM without im2col

## Cases

### [ARM-software/ComputeLibrary](../../analyses/ARM-software__ComputeLibrary.md)

- Evidence: [src/core/NEON/kernels/arm_gemm/gemm_hybrid_indirect.hpp · GemmHybridIndirect](https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/gemm_hybrid_indirect.hpp)
- Use in training: CPU convolutional encoder

### [google/XNNPACK](../../analyses/google__XNNPACK.md)

- Evidence: [src/indirection.c · xnn_indirection_init_conv2d](https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/indirection.c)
- Use in training: Remove im2col memory and copies in CPU image observation encoder convolutions
- Pitfalls: Indirection buffer rebuilt when input buffer address or size changes

```
indirection_buffer[index] = (const void*)
  ((uintptr_t) input + (input_y * input_width + input_x) * input_pixel_stride);
...
indirection_buffer[index] = zero_buffer;
```

