# NVIDIA/TensorRT-LLM — NVIDIA's official LLM inference

## Overview
Composed of a PyTorch backend (`tensorrt_llm/_torch`) and a C++ runtime and kernels (`cpp/`). The densest register-level tricks are in the decode attention XQA (`cpp/kernels/xqa`), the communication-fused kernels (`communicationKernels`), and the CUTLASS configuration heuristics.

## Speed claims
No fixed numeric claims were confirmed in this commit.

## Techniques
### 1. XQA decode attention
- **GQA head grouping = MMA M axis**: `defines.h` HEAD_GRP_SIZE (default 8), ctaNbQHeads of `mha_sm90.cu` = roundUp(headGrpSize*beamWidth, 64) → K/V are read once and used for 8 Q heads, turning matrix-vector products into GMMA matrix multiplications. Speculative decoding with short Q lengths uses SWAP AB (tokens on the M axis, rounded up to units of 8).
- **Warp-group specialization**: `__launch_bounds__(128*3, ...)`; warpIdx.z==0 does QK GMMA+softmax, 1 does PV GMMA, 2 is the Q/K/V load warp (TMA). Register budget and occupancy are tuned with `headElems*ctaNbQHeads <= 128*16 ? 3 : 2`.
- **Multi-block**: nbSubSeq CTAs split the KV and then merge. Minimum tile-count threshold (the code says "need tuning").
- **PDL**: ENABLE_PDL defaults to 2 (aggressive), preExit()/acqBulk().
- KV cache format: contiguous/paged (TOKENS_PER_PAGE 16~128), vLLM/SGLang-compatible layout (PAGED_KV_CACHE_LAYOUT=1), cache element fp16/int8/fp8.
- Old MMHA: K cache [B,H,Dh/x,L,x] (x = number of elements in 16B) → 16B vector loads per thread.

### 2. Lamport all-reduce fusion
```cpp
int data_offset = flag_value % 3;  int clear_offset = (flag_value + 2) % 3;
float4 clear_vec = get_neg_zero();   // clear the receive buffer with -0.0
cudaGridDependencySynchronize();     // PDL
... done &= !is_neg_zero(vals[r]);   // decide whether data has arrived from the value itself
```
- One-shot, with no flag or barrier round trips. If tokens ≤ kOneShotMaxToken, one-shot, otherwise two-shot. Residual, RMSNorm and FP8/FP4 quantization are in the same kernel epilogue.

### 3. Wave quantization score
`cutlass_heuristic.cpp` estimate_best_config_from_occupancies: score = ceil(waves) - waves (fractional part) → idle fraction of the last wave. Within a slack of 0.1, prefer the fewer waves; on ties, deeper stages and smaller split-k. If n ≥ SM*256, split-k is forbidden.

### 4. In-flight batching
`capacityScheduler.cpp`: MaxUtilization (pause the last started request when KV runs short), GuaranteedNoEvict, Static.

## Verification and measurement
- XQA gtest + Eigen reference (RefChecker.cuh). XQA_ZERO_FILL=1 affects measurement (README).

## Anti-patterns
- Measuring performance with zero input may differ from real behavior.

## Sources
- https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/defines.h
- https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/mha_sm90.cu
- https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/README.md
- https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/mmha_notes.md
- https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu
- https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/cutlass_kernels/cutlass_heuristic.cpp
- https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/batch_manager/capacityScheduler.cpp
