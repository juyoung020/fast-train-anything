# alibaba/MNN analysis

## Overview
Lightweight inference engine. CPU (ARMv7/v8/v8.2 fp16, sdot/v8.6 i8mm/SME2, x86 AVX2/512), GPU (OpenCL, Metal, Vulkan, CUDA), and the on-device LLM engine in transformers/llm. Commit `052fca7`.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| KV-INT8 lowers short-context prefill by 5–14% | docs/transformers/llm.md | Metal, a figure on the losing side |

## Techniques
1. **12x8 hand-written assembly GEMM** (`source/backend/cpu/arm/arm64/MNNPackedMatMul.S`). v0~v2 = A (12), v3~v4 = B (8), v8~v31 = 24 C registers. The first iteration is done with `fmul` to eliminate zero-initializing the accumulators, and k is unrolled twice. The remaining columns use `MNNPackedMatMulRemain.S`.
2. **Epilogue-fused clamp**: min/max of postParameters are dup'ed into v6/v7 and applied just before output.
3. **Strassen cost gate** (`StrassenMatmulComputor.cpp::_generateMatMul`). The read/write cost of 7·4·4x additions × penalty is compared with the multiplication savings, and one level of recursion is taken only when profitable.
4. **Lazy memory layout** (`BufferAllocator.cpp::DeferBufferAllocator`). alloc/free are simulated before execution and nodes are merged to the left (`fuse_to_left`); only offsets are fixed in `compute()`, then realloc is done once and tensor pointers are set to base+offset.
5. **KV cache quantization and flash-attention bitfield** (`docs/transformers/llm.md::attention_mode`).
6. **mmap and chunking**: weights and KV are mmapped, and token splitting suppresses peak memory.
7. **Heterogeneous core partitioning**: the workload ratio between SME2 cores and NEON cores is specified separately for prefill and decode.

## Verification and measurement
Per-operator unit tests (test/), and llm_bench measures prefill and decode separately.

## Anti-patterns
- The Strassen penalty is a per-core constant + FIXME: no measured calibration.
- dynamic_option 8+n makes prefill much slower on short prompts (admitted in the documentation).

## Sources
- https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/source/backend/cpu/arm/arm64/MNNPackedMatMul.S
- https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/source/backend/cpu/compute/StrassenMatmulComputor.cpp
- https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/source/core/BufferAllocator.cpp
- https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/docs/transformers/llm.md
