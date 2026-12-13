# ByteDance-Seed/Triton-distributed — distributed overlap as a compiler primitive

## Overview
Triton 3.7 out-of-tree plugin. `triton_dist.language` opens `rank/num_ranks/symm_at`, `wait/consume_token/notify` and all NVSHMEM device functions (`putmem_signal_nbi_block` etc.) inside Triton kernels. On top of it sit TP (AG+GEMM, GEMM+RS, GEMM+AR), EP (all-to-all, low-latency a2a), SP (Ulysses, AG attention), distributed flash-decode, MegaTritonKernel, FlashComm (CUDA/CuTeDSL EP library), and LittleKernel (a new DSL). Paper: TileLink (MLSys25).

## Speed claims
| Item | Value | Condition |
|---|---|---|
| Qwen3-32B decode | eager 49.69 / cudagraph 10.80 / mega 7.41 ms | 8xH800 TP8, bs1 |
| Qwen3-8B decode | 5.49 → 3.33 ms | same |
| EP dispatch (SM90 prefill M=4096) | 1.345 ms, NVLink 149–152 GB/s | 4 GPU, 256E top8 |
| SM100 vs SM90 | dispatch 2.39x, combine 2.28x | same |
| MXFP8 dispatch | row 14,336→7,424 B | H=7168 |

## Techniques
- **wait + consume_token**: each tile of a persistent GEMM waits with `dl.wait(...,"gpu","acquire")` on the flag for the rank range it needs, and the returned token is tied to the tensor descriptor so the compiler cannot hoist the load.
- **swizzle**: with `threadblock_swizzle_allgather_gemm_kernel`, each rank starts computing from its own piece (same principle as Flux).
- **FlashComm**: per-destination-rank token-deduplicating dispatch, weighted zero-copy combine, in-kernel MXFP8 quantization, fixed-buffer chunked EP (`EPChunkPlanner`), and Dispatch+FC1 / FC2+Combine persistent megakernels.
- **Cost model**: estimates reduce-scatter time from sysfs NIC speed and NVLink topology.

## Use in training
In MoE training, dispatch is shrunk to FP8 and fixed-buffer chunking prevents OOM. Replace TP training GEMMs with Triton overlap kernels. RL rollout decode uses a megakernel.

## Anti-patterns
- The default branch is Triton 3.7 only and Ascend uses a 3.4 branch, so version pinning is strict.

## Sources
- https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/docs/primitives.md
- https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/python/triton_dist/kernels/nvidia/allgather_gemm.py
- https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/docs/flashcomm/index.rst
- https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/docs/getting-started/megakernel/megakernel.md
