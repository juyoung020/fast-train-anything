# Vahe1994/AQLM

## Overview
AQLM, which compresses LLMs to 1~2 bits with additive quantization (AQ), and PV-tuning (NeurIPS 2024 oral). A group of 8 weights is expressed as a sum of entries from M codebooks (example: 1x16 = 1 codebook with 16-bit codes → 2 bits per weight). The inference library `aqlm` automatically selects CUDA/Triton/Numba kernels per codebook shape.

## Speed claims
| Claim | Source |
|---|---|
| 3x with CUDA Graph | README.md (notebook) |
| More than 2x by bypassing L1 with ld.cg | comment in cuda_kernel.cu |

## Techniques
### 1. Additive codebooks + beam search (`src/aq.py`, `beam_search_xtx.py`)
After k-means initialization, codes are updated by beam search, with the objective being weight MSE or ‖(W−Ŵ)X‖² (weighted by XᵀX).

### 2. CUDA kernels (`cuda_kernel.cu`)
- `Code1x16MatVec`: the 65536-entry codebook does not fit in shared memory, so it is read from global memory with `ld.cg.global.v4.u32` (L1 bypass) 128 bits at a time. Input B gets +1 padding in shared memory, accumulated in `__hfma2` and then reduced by warp shuffle.
- `Code2x8MatVec`: the 256x2 codebook is placed in shared memory as **8 copies rotated per lane** (`sh_code[8*i + (j+lane)%8] = dec`), so random index lookups go to different banks.
- `*_Dequant` version: for large batches, dequantize and then cuBLAS.

### 3. Kernel selection (`kernel_selector.py`)
The kernel is decided by the tuple (number of codebooks, size, group, trained or not). At run time it switches between matvec ↔ dequant+matmul depending on batch size.

### 4. CPU LUT (`numba_kernel.py`)
The table of inner products between input groups and all codebook entries is computed first, and the output is a sum of table lookups. `numba.njit(parallel=True)` + `prange`.

### 5. PV-tuning (`src/pv_optimizer.py`)
Parameters are split by role into quantized weights, codebooks/scales, and unquantized. Continuous ones use Adam, and discrete codes are reassigned by beam search to be close to the updated dequantized weights. Mixed with STE through delta_decay.

## Use in training
- When doing random lookups into small tables (interpolation tables, discrete action embeddings) on the GPU, replicated and rotated placement removes bank conflicts.
- Separate rollout (small batch) and update (large batch) paths.
- An alternating continuous/discrete scheme for optimizing discrete variables.

## Anti-patterns
1x16 has good accuracy but the codebook does not fit in cache, so it is more than 2x slower than QuIP# (QuIP# README table).

## Sources
- https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu
- https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/kernel_selector.py
- https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/numba_kernel.py
- https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/pv_optimizer.py
