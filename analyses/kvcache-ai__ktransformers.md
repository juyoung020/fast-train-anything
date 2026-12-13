# kvcache-ai/ktransformers — GPU+CPU heterogeneous MoE

## Speed claims
| Claim | Condition |
|---|---|
| DeepSeek-R1-0528 FP8 total 227.85 tok/s, output 87.58 tok/s | 8×L20 + Xeon Gold 6454S, 8 concurrent |
| 6–12x over ZeRO-Offload in MoE SFT | Repository benchmark |

## Techniques
1. **AMX tile GEMM** (`kt-kernel/operators/amx/la/amx_kernels.hpp` GemmKernel133): TMM0-2 = A 16 rows ×3, TMM3 = B (VNNI order), TMM4-6 = C. One B is reused by three A → `_tile_dpbssd` ×3. bf16, int4 and fp8 variants (GemmKernel224BF/Int8, etc.).
2. **Heterogeneous placement**: hot experts and attention on the GPU, cold experts on the CPU (README). Activations move instead of weights.
3. **Thread pool** (`cpu_backend/worker_pool.cpp`): per-NUMA-node InNumaPool, `curr_.fetch_add(block)` work stealing, waiting threads use cv.wait only after a 50ms spin.
4. **NUMA pinning**: threads and memory nodes pinned with numa_bind / hwloc, NumaJobDistributor.

## Use in training
- MoE policy training and rollout larger than VRAM: overlap CPU compute with the GPU to reduce GPU idle.
- Short CPU jobs per layer → spin then waiting pool.

## Sources
- https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/operators/amx/la/amx_kernels.hpp
- https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/operators/amx/moe_base.hpp
- https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/cpu_backend/worker_pool.cpp
- https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/cpu_backend/worker_pool.h
- https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/README.md
