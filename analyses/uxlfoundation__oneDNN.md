# uxlfoundation/oneDNN

## Overview
A CPU deep-learning backend for PyTorch/TF/OpenVINO/ORT. Xbyak JIT, with BRGeMM as the core kernel.

## Techniques
1. **Run-time JIT** (`runtime-jit-asm-kernel`): `src/cpu/x64/jit_generator.hpp`.
2. **Accumulator register assignment** (`register-blocked-microkernel`): `jit_brgemm_kernel.cpp`
```cpp
Vmm accm(int ld_block, int bd, int ld) const noexcept {
    return Vmm(max_effective_vregs - 1 - (bd * ld_block + ld));
}
```
Accumulators go from the top of the register file down, with broadcast/load registers below. The tile shrinks by the registers the post-ops use.
3. **Batch-reduce GEMM** (`batch-reduce-gemm`): C += Σ A_i B_i in a single kernel.
4. **Post-ops fusion** (`epilogue-fusion`).
5. **AMX/VNNI/bf16** (`matrix-extension-outer-product`).
6. **Blocked format nChw16c** (`simd-element-packing`).
7. **Primitive cache** (`jit-kernel-compile-cache`).
8. **prefetchw** (`software-prefetch-distance`).

## Verification and measurement
benchdnn (accuracy and performance modes), `ONEDNN_VERBOSE`, JIT dump (`inspecting_jit.md`), and comparison with the ISA lowered via `ONEDNN_MAX_CPU_ISA`.

## Use in training
Bucket variable shapes to keep the JIT cache hit, fuse Linear+bias+activation in CPU inference, and keep the blocked format between consecutive operations.

## Sources
- https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/cpu/x64/brgemm/jit_brgemm_kernel.cpp
- https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/doc/ukernel_api/operations/brgemm.md
- https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/doc/common_concepts/understanding_memory_formats.md
