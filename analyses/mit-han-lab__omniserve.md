# mit-han-lab/omniserve (QServe + LServe)

## Overview
Integrates W4A8KV4 serving (QServe) and sparse-attention long-context serving (LServe). The key: "the bottleneck of INT4 serving is dequantization on slow CUDA cores (20~90% overhead)". So 4-bit weights are restored only to INT8 to use INT8 tensor cores, and the restoration is done with register-level parallelism too.

## Speed claims
| Model | A100 | L40S | Source |
|---|---|---|---|
| Llama-3-8B | 1.2x | 1.4x | README (vs TensorRT-LLM) |
| Qwen1.5-72B | 2.4x | 3.5x | Same |

## Techniques
### 1. Two-stage quantization + INT8 tensor cores
INT8 with a per-channel FP scale → UINT4 with a per-group INT8 scale and zero point. At run time UINT4→INT8 is restored and then `mma.sync.m16n8k32.s32.s8.s8.s32`; the FP scales (wscales, ascales) are applied once in the epilogue.

### 2. SWAR dequantization (`share_to_reg_one_stage_B`)
```cpp
uint32_t loaded_0 = loaded.x & 0x0F0F0F0F;          // 4 nibbles
uint32_t ptr_0 = loaded_0 * scale_0;                // multiply 4 bytes at once
ptr[0] = __vadd4(ptr_0, __byte_perm(packed_zeros, 0, 0x00000000));
```
This works only if the two-stage quantization guarantees that the range stays inside a byte.

### 3. GEMM skeleton
cp.async.cg + L2 cache hints in a multistage pipeline, shared-memory padding, `ldmatrix`, and a log_tile raster swizzle with `get_block_idx_mapping`.

### 4. KV4 attention
Key outliers are mitigated with SmoothAttention, and dequantization happens in the decode attention kernel.

## Use in training
To run a low-bit deployed policy on integer tensor cores, design the quantization so the "restored result is in INT8 range". Use SWAR for small integer groups.

## Anti-patterns
If you only reduce bits and put dequantization on CUDA cores, it is actually slower at large batch.

## Sources
- https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu
- https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/README.md
