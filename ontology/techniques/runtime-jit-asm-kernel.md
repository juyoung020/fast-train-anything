# Encode machine code directly per GEMM descriptor (M,N,K,ld,dtype,flags) with m_blocking×n_blocking accumulators, fully unrolled ("build once (`runtime-jit-asm-kernel`)

- Category: `codegen`
- Bottleneck: `instruction-throughput`, `launch-overhead`, `register-pressure`
- Repositories: 3

Also known as: For each GEMM descriptor (M,N,K,ld,dtype,flags) directly encode m_blocking x n_blocking accumulators and fully unrolled machine code ("build once, deploy everywhere") / Generate dedicated machine code at run time per combination of shape, data type, ISA and post-op with the Xbyak-based jit_generator (BRGeMM kernels, etc.) / Generate row/column register-block (rowRegs x colRegs) GEMM kernels and embedding-lookup kernels with asmjit per shape, prefetch distance and weight presence

## Cases

### [libxsmm/libxsmm](../../analyses/libxsmm__libxsmm.md)

- Evidence: [src/generator_gemm_avx512_microkernel.c · i_m_blocking / i_n_blocking / l_m_vector](https://github.com/libxsmm/libxsmm/blob/55c1e2da67b047420091eadf7b56898a861933ef/src/generator_gemm_avx512_microkernel.c), [src/generator_gemm_aarch64.c · AArch64 generator](https://github.com/libxsmm/libxsmm/blob/55c1e2da67b047420091eadf7b56898a861933ef/src/generator_gemm_aarch64.c)
- Use in training: Use shape-fixed specialized kernels for small block matrices (per-joint 6x6, element stiffness matrices, small MLP layers)
- Pitfalls: README: at large sizes M/K unrolling bloats code and lack of cache tiling makes it inefficient
- Pitfalls: Supported GEMM limited to alpha=1, beta∈{0,1}, TransA='N'

```
unsigned int l_m_vector = ( i_m_blocking % i_micro_kernel_config->vector_length == 0 ) ?
    i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
```

### [pytorch/FBGEMM](../../analyses/pytorch__FBGEMM.md)

- Evidence: [src/GenerateKernel.cc · common kernel generation](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/GenerateKernel.cc), [src/EmbeddingSpMDM.cc · GenEmbeddingSpMDMLookup](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/EmbeddingSpMDM.cc)
- Use in training: Shape-specialized generation of CPU lookup hot loops for recommendation and embedding training

### [uxlfoundation/oneDNN](../../analyses/uxlfoundation__oneDNN.md)

- Evidence: [src/cpu/x64/jit_generator.hpp · jit_generator](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/cpu/x64/jit_generator.hpp), [src/cpu/x64/brgemm/jit_brgemm_kernel.cpp · jit_brgemm_kernel_t](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/cpu/x64/brgemm/jit_brgemm_kernel.cpp)
- Use in training: In a fixed-shape training loop, keep reusing the kernel generated at the first step
- Pitfalls: Generation cost is large so generating on every call without a cache is a loss -> primitive cache

