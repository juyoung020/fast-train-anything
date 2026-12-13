# pytorch/FBGEMM (CPU path)

## Overview
The PyTorch quantization CPU backend. asmjit-generated int8 GEMM and embedding lookup + a requantization output pipeline.

## Techniques
1. **int8 dot instructions** (`int8-dot-instructions`): `src/GenerateKernelU8S8S32ACC32.cc`:
```cpp
a->vpmaddubsw(res1, AReg, BReg);      // u8×s8 → s16 pair sum (beware of saturation)
a->vpmaddwd(res1, oneReg, res1);      // ×1 → s32
a->vpaddd(acc, res1, acc);
a->vpdpbusd(acc, AReg, B);            // one VNNI instruction
```
2. **asmjit JIT** (`runtime-jit-asm-kernel`) — GEMM, `EmbeddingSpMDM.cc`.
3. **Code cache with less lock contention** (`jit-kernel-compile-cache`, thread-sync-reduction): `src/CodeCache.h`: shared_lock lookup → if absent, unique_lock + promise, and other threads wait on a shared_future.
4. **Requantization fusion** (`fixed-point-requantization`): `QuantUtilsAvx2.cc`: clip before conversion.
5. **prefetch**: the next B block, and the next index for embeddings.
6. **PackBMatrix** prepacking + column offsets.

## Verification
`src/RefImplementations.cc` comparison with a reference implementation, `test/`.

## Sources
- https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/GenerateKernelU8S8S32ACC32.cc
- https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/CodeCache.h
- https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/QuantUtilsAvx2.cc
