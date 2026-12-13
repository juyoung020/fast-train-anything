# HazyResearch/ThunderKittens analysis

## Overview
A tile-primitive library embedded in CUDA. Register tile `rt`, shared tile `st` (automatic swizzle), global layout `gl`, with TMA, wgmma, tcgen05 and semaphores as short functions. The philosophy is "GPUs want small tiles". Commit read: `67845f5`.

## Speed claims (educational_b200/README.md, 4096³ BF16)
| Stage | Content | TFLOPs |
|---|---|---|
| 01/02 | Simple loop FP32/BF16 | 6 |
| 03 | Shared memory | 11 |
| 04 | WMMA | 26 |
| 05 | TMA + WMMA | 55 |
| 06 | tcgen05 + TMA | 293 |
| 07 | Warp specialization (TMA loader + MMA issue) | 731 |
| 08 | Epilogue pipeline | 1050 |
| 09 | 2-CTA cluster | 1285 |
| Final bf16_b200 | | 1540 |

## Techniques
1. **Warp specialization + semaphore ring** (`kernels/attention/mha_h100/mha_h100.cu`): 1 producer + 3 consumer warp groups. `k_smem_arrived`/`compute_done` semaphores and phase bit `(idx/stages)%2`.
2. **Register reallocation**: producer 32, consumer 160.
3. **Tile-operation attention**: `row_max → mul(log2e*scale) → sub_row → exp2 → mul_row → mma_AB`.
4. **st swizzle**: 32/64/128B depending on column bytes.
5. **Epilogue pipeline** (level_08): 731→1050.
6. **2-CTA cluster** (level_09): 1050→1285.

## Verification and measurement
The launcher compares with a host reference, make run in each folder prints TFLOPs, and a cuBLAS(Lt) baseline kernel is included.

## Anti-patterns
- Computing BF16 directly on CUDA cores is slower than FP32.

## Use in training
The per-stage numbers show the priority of "what is the big win": tensor-core instructions (×5) > warp specialization (×2.5) > epilogue overlap (×1.4) > cluster (×1.2).

## Sources
- https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/attention/mha_h100/mha_h100.cu
- https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_b200/README.md
- https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_h100/README.md
- https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/include/types/shared/st.cuh
