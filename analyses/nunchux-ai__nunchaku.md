# nunchux-ai/nunchaku (SVDQuant)

## Overview
A W4A4/NVFP4 inference engine for diffusion models. SVDQuant: W = L1·L2 (16-bit low rank, absorbs outliers) + 4-bit residual. The core is eliminating the extra memory round trip of the low-rank branch (57% latency) with kernel fusion.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| 8.7x over BF16 (including the effect of removing offload), 3x over NF4 | README.md | 4090 Laptop 16GB, FLUX 12B, E2E |
| Desktop 4090 3.0x over NF4, laptop total 10.1x | README.md | |
| RTX 5090 NVFP4 3.1x over BF16 | README.md | |
| Naive low-rank branch overhead 57% | README.md | rank 32 |
| Minimum 4GiB with per-layer offload | README.md | v0.1.4 |

## Techniques
### 1. Fusion principle
"Fuse kernels that use the same input, and kernels that write the same output." `quantize_w4a4_fuse_lora_kernel` = activation load → low-rank down projection (`EpilogueLoraDown`) → smoothing + 4-bit quantization (`EpilogueQuantize`). The up projection is the epilogue of the 4-bit GEMM.

### 2. Epilogue quantization
`quantize_w4a4_fp4_from_fpsum_warp`: from the MMA result fragment, shuffle-max among lanes of the same group → scale → FP4 packing `<< (laneId % 4 * 8)`. Written directly in the next layer's input format.

### 3. FP4 MMA microscaling
m16n16k64 FP4 MMA, with scales laid out per lane as 4x32 bundles per uint32.

### 4. Layer-wise offload (`src/Module.h::LayerOffloadHelper`)
On the compute stream, compute layer i (waiting for the load-complete event); on the load stream, free layer i-1 and upload layer i+1 (waiting for the compute-complete event). Submitting compute first gives overlap even without pinned memory. Works around the WDDM flush. The first block stays resident.

### 5. First-Block Cache (`nunchaku/caching/fbcache.py`)
If the relative change of the first-block residual is < the threshold, the remaining blocks are skipped and the cached residual is used.

## Use in training
- QLoRA-style setups (main path 4-bit + LoRA 16-bit) can apply this fusion principle as is.
- The round trip high-precision output → memory → requantization is removed with epilogue quantization.
- If the teacher or a large critic is bigger than VRAM, stream layers with two streams.

## Anti-patterns
Running the auxiliary low-rank branch separately costs 57%. Writing the similarity check as a Python if synchronizes every step (estimated).

## Sources
- https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/kernels/zgemm/gemm_w4a4.cuh
- https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/Module.h
- https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/nunchaku/caching/fbcache.py
