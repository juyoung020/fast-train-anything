# Remap thread-to-element so a warp accesses consecutive addresses (coalescing) (`coalesced-thread-mapping`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `uncoalesced-access`
- Repositories: 2

Also known as: Change the thread-to-element mapping so warps access contiguous addresses (coalescing) / Performance checklist; coalesced access example

## Cases

### [gpu-mode/lectures](../../analyses/gpu-mode__lectures.md)

- Evidence: [lecture_008/coalesce.cu · coalesced vs uncoalesced copy comparison](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_008/coalesce.cu)
- Use in training: First priority when checking state array access

### [leimao/CUDA-GEMM-Optimization](../../analyses/leimao__CUDA-GEMM-Optimization.md)

- Evidence: [src/00_non_coalesced_global_memory_access.cu · gemm_v00](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/00_non_coalesced_global_memory_access.cu), [src/01_coalesced_global_memory_access.cu · gemm_v01](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/01_coalesced_global_memory_access.cu), [https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/ · 10.2.1 Coalesced Access to Global Memory (High Priority)](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- Effect: claim: 0.278 -> 1.72 TFLOPS (6.2x); source: README.md; conditions: RTX 3090 FP32 4096^3
- Use in training: First check - lay out and index env state arrays so the entity axis maps to threadIdx.x
- Pitfalls: Code looks the same but swaps one x/y index — no SASS difference, only whether hardware coalesces

