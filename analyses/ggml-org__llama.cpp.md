# ggml-org/llama.cpp — quantization-centered C/C++ inference

## Overview
An inference engine with multiple backends such as CPU, CUDA, Metal and Vulkan. The core idea is "store weights in blockwise quantization, quantize activations on the fly to int8 (q8_1) and do integer dot products". GPU kernels go from dp4a (older) → int8 MMA (`mma.cuh` tile<16,8,int>), and the CPU does the same with NEON vdotq_s32 / vmmlaq_s32 (i8mm) / SVE.

## Speed claims
No fixed numeric claims (users measure with llama-bench).

## Techniques
1. **q8_1 activation quantization + integer dot product**: `quantize.cu` quantize_q8_1: d=amax/127 per block of 32, integer sum with warp_reduce_sum → `ds = (d, d*sum)`. `vecdotq.cuh`:
```cpp
const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;   // 4 nibbles = 4 int8
sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi);
return d4 * (sumi * ds8f.x - (8*vdr/QI4_0) * ds8f.y);  // zero point -8 applied once through the sum
```
2. **Per-generation measured tables**: CASE (format, threads, occupancy, I, J, SRAM layout, K, stream_k, fallback) in 10 files such as `mmq-config-ampere.cuh`. MMQ_ITER_K=256 (512 for FP4).
3. **stream-k + fixup**: in `mmq.cuh` mul_mat_q_process_tile, partial sums are written to tmp_fixup and a cleanup kernel adds them.
4. **MMVQ (batch 1~8 decode)**: `mmvq.cu` calc_nwarps/calc_rows_per_block decide the number of columns, the number of warps per architecture and rows per block (e.g. a comment that nwarps=8 is favorable on RDNA4).
5. **Quantized-KV flash-attention**: `fattn-vec.cuh`: Q is quantized to Q_i32/Q_ds and dotted with quantized K as integers, online softmax with KQ_max/KQ_sum in registers, and half2 accumulation when V_DOT2_F32_F16 is available.
6. **CPU interleaved repacking**: `repack.cpp` make_block_q4_0x4/x8: the scales of 4~8 blocks are gathered up front and the nibbles interleaved → vmmlaq handles several rows at once.
7. **mmap weights**: `src/llama-mmap.cpp`.
8. **Speculative decoding**: `common/speculative.cpp`: draft models (simple, EAGLE3, MTP, etc.) + n-gram (simple, map-k, cache) methods. The draft sampler is rebuilt with the target temperature and seed (so the rejection-sampling formula is correct).

## Use in training
- Edge (ARM) RL rollout: quantize the policy to Q4/Q8 + int8 integer dot products of activations.
- Quantized KV for long contexts in the evaluation loop.

## Verification
- tests/test-backend-ops.cpp: compares all backend operations against the CPU.

## Sources
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/quantize.cu
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/vecdotq.cuh
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/mmq.cuh
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/mmq-config-ampere.cuh
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/mmvq.cu
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/fattn-vec.cuh
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cpu/arch/arm/quants.c
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cpu/repack.cpp
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/common/speculative.cpp
