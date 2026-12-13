# deepseek-ai/DeepGEMM analysis

## Overview
FP8/FP4/BF16 GEMM and MoE grouped GEMM for DeepSeek-V3 training and inference. A lightweight codebase that borrows CUTLASS/CuTe concepts but reduces template dependence, compiling every kernel at run time with JIT (DeepJIT). Commit read `09e7d8e`.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| Up to 1550 TFLOPS | README.md (2025.04.18) | H800, FP8, shape not stated |
| Matches or beats expert-tuned libraries | README.md | Qualitative |

## Techniques
1. **Fine-grained block-scaled FP8** (`impls/sm90_fp8_gemm_1d2d.cuh`): A 1x128, B 128x128 scales. Scales are also loaded with TMA on the same full barrier (included in `arrive_and_expect_tx` bytes).
2. **FP32 promotion accumulation**: the wgmma FP8 accumulation is finished at every K block (`warpgroup_wait<0>`), multiplied by `scale_a*scale_b` on the CUDA cores and added into `final_accum` registers.
   ```cpp
   WGMMA::wgmma(a_desc, b_desc, accum, k);
   ptx::warpgroup_wait<0>();
   shifted_accum[i*4+0] += (predicate ? scale_0_0 : scale_0_1) * accum[i*4+0];
   ```
3. **Register reallocation**: TMA 40, math 248 (128 threads)/232.
4. **mbarrier ring**: full (arrival 1)/empty (multicast CTA × math warps) barriers, number of stages = (232448 - fixed part)/per-stage size, max 16, min 3 (small tiles 4).
5. **Analytic cost model** (`heuristics/sm90.hpp::get_layout_info`): per candidate, L1/L2 moved bytes / bandwidth (B/cycle) → max(L1, L2) / wave efficiency. With one wave, multicast is disallowed. Chosen immediately with no measurement.
   ```cpp
   float wave_efficiency = float(num_blocks) / (num_waves * desc.num_sms);
   int64_t num_cycles = std::max(num_l1_cycles, num_l2_cycles) / wave_efficiency;
   ```
6. **Run-time JIT**: shapes and blocks are baked in as constants at compile time, so no CUDA compilation is needed at install. From NVCC 12.9 the compiler does FFMA interleaving, so the old SASS post-processing was removed.
7. **M-axis grouped MoE GEMM**: N and K fixed, a contiguous layout where token segments are joined with block alignment / a masked layout for decoding.

## Verification and measurement
`tests/` compares with a torch reference + prints TFLOPS and GB/s.

## Anti-patterns
- Keeping FP8 casting and transposition as separate operations is slow (the README recommends fusing them into the preceding kernel).
- Scale formats differ per architecture (FP32 vs UE8M0 packing), so be careful when sharing code.

## Use in training
In FP8 training: block scaling + periodic FP32 promotion; for GEMMs with widely varying shapes, choose the configuration with an analytic model; make fixed dimensions JIT constants.

## Sources
- https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md
- https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh
- https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm90.hpp
- https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/common.hpp
- https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/runtime/jit.hpp
