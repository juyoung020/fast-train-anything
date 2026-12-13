# Portable Prefetch (_mm_prefetch T0 / __builtin_prefetch), FlushCacheline and Pause functions (`software-prefetch-distance`)

- Category: `memory-layout`
- Bottleneck: `cache-miss`, `latency-bound`, `memory-bandwidth`
- Repositories: 8

Also known as: Before the main loop, prefetch each A row and B with PRFM PLDL1KEEP at 64-byte intervals / Explicit prefetch via __pldx (read/write, cache level L1-SLC, KEEP/STRM) and range prefetch / In the packing loop, prefetch two cache lines of the next 8 rows with prfm pldl1keep / Insert next-block prefetch into the kernel via generator a/b prefetch controls (ace_a_prefetch_ctrl etc.) / Insert prefetchw (write intent) on output C/D with brgattr.hint_prefetchw / Portable Prefetch (_mm_prefetch T0 / __builtin_prefetch), FlushCacheline and Pause; matvec omits prefetch after measuring 'no gain prefetching next 1-3 rows' / Prefetch packed blA/blB a fixed distance ahead (+48, +16*LhsProgress); add rhs prefetch only on Arm/MIPS / Prefetch the next B block (B_pf) and the next-index row of the embedding with prefetcht0 - for embeddings the prefetch distance is a kernel-generation argument

## Cases

### [ARM-software/acle](../../analyses/ARM-software__acle.md)

- Evidence: [main/acle.md · Memory prefetch intrinsics: __pld / __pldx / __pldx_range](https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/main/acle.md)
- Use in training: In CPU sims, pull the next entity state or indirection table a few iterations ahead
- Pitfalls: May be implemented as a no-op per spec - measure the effect
- Pitfalls: STRM (use once, discard) keeps large streaming buffers from polluting the cache

```
void __pldx(/*constant*/ unsigned int /*access_kind*/,
            /*constant*/ unsigned int /*cache_level*/,
            /*constant*/ unsigned int /*retention_policy*/,
            void const volatile *addr);
```

### [PaddlePaddle/Paddle-Lite](../../analyses/PaddlePaddle__Paddle-Lite.md)

- Evidence: [lite/backends/arm/math/packed_sgemm.cc · prepackA_8x12 (inline asm)](https://github.com/PaddlePaddle/Paddle-Lite/blob/8c07d68f8508b722b903f366dc6a84efb2e086ef/lite/backends/arm/math/packed_sgemm.cc)
- Use in training: Explicitly prefetch the next cache line in CPU loops that sweep several entity-state arrays at once
- Pitfalls: Little gain on sequential access that the hardware prefetcher handles well - effective when walking several rows at once

```
"prfm   pldl1keep, [%[ptr0]]        \n"
"prfm   pldl1keep, [%[ptr0], #64]   \n"
"prfm   pldl1keep, [%[ptr1]]        \n"
...
```

### [google/XNNPACK](../../analyses/google__XNNPACK.md)

- Evidence: [src/f32-gemm/4x8-aarch64-neonfma-cortex-a53.S.in · PRFM PLDL1KEEP](https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/f32-gemm/4x8-aarch64-neonfma-cortex-a53.S.in)
- Use in training: In-order cores have weak hardware prefetch so software prefetch helps a lot (inferred)

```
PRFM        PLDL1KEEP,  [x3,  0]    // Prefetch A
PRFM        PLDL1KEEP, [x5,   0]    // Prefetch B
```

### [google/highway](../../analyses/google__highway.md)

- Evidence: [hwy/cache_control.h · Prefetch / FlushCacheline / Pause](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/cache_control.h), [hwy/contrib/matvec/matvec-inl.h · MatVecAddImpl (No clear win from prefetching from the next 1..3 rows.)](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/matvec/matvec-inl.h)
- Use in training: Add prefetch only for indexed indirect access (replay sampling, neighbor lists), not sequential loops
- Pitfalls: Sequential streams are already handled by hardware prefetchers; software prefetch only after measuring

```
_mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
__builtin_prefetch(p, /*write=*/0, /*hint=*/3);
```

### [libeigen/eigen](../../analyses/libeigen__eigen.md)

- Evidence: [Eigen/src/Core/products/GeneralBlockPanelKernel.h · internal::prefetch(blB + (48 + 0)) / prefetch(blA + (MrPackets * (KVAL) + 16) * LhsProgress)](https://github.com/libeigen/eigen/blob/4ac692e5408be98af64a5944f2ef45ad60d421f3/Eigen/src/Core/products/GeneralBlockPanelKernel.h)
- Use in training: For packed contiguous buffers, fix prefetch distance as a constant with no branches
- Pitfalls: Valid prefetch targets differ by architecture

```
internal::prefetch(blA + (MrPackets * (KVAL) + 16) * GEBPTraits::LhsProgress);
if (EIGEN_ARCH_ARM || EIGEN_ARCH_MIPS) {
  internal::prefetch(blB + (NrCols * (KVAL) + 16) * GEBPTraits::RhsProgress);
```

### [libxsmm/libxsmm](../../analyses/libxsmm__libxsmm.md)

- Evidence: [src/generator_gemm_avx512_microkernel.c · ace_a_prefetch_ctrl / ace_b_prefetch_ctrl](https://github.com/libxsmm/libxsmm/blob/55c1e2da67b047420091eadf7b56898a861933ef/src/generator_gemm_avx512_microkernel.c)
- Use in training: Prefetch the next matrix when calling batched small GEMMs back to back

### [pytorch/FBGEMM](../../analyses/pytorch__FBGEMM.md)

- Evidence: [src/GenerateKernelU8S8S32ACC32.cc · a->prefetcht0(x86::dword_ptr(B_pf, ...))](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/GenerateKernelU8S8S32ACC32.cc), [src/EmbeddingSpMDM.cc · prefetch argument / prefetcht0](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/EmbeddingSpMDM.cc)
- Use in training: When reading rows scattered by index, as in replay and embeddings, prefetch a few indices ahead

### [uxlfoundation/oneDNN](../../analyses/uxlfoundation__oneDNN.md)

- Evidence: [src/cpu/x64/brgemm/jit_brgemm_kernel.cpp · prefetchw(ptr[reg_aux_C]) / brgemm_prfw_loop_store](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/cpu/x64/brgemm/jit_brgemm_kernel.cpp)
- Use in training: Acquire ownership before the output store in advance to hide RFO latency

