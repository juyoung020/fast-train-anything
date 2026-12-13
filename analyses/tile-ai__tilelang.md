# tile-ai/tilelang analysis

## Overview
A TVM-based tile DSL. The compiler takes care of pipelining, swizzling, MMA selection and layout inference so kernels can be written short. Commit read `b24128c`.

## Speed claims
| Claim | Source |
|---|---|
| DeepSeek V3.2 top-k selector about 1.9x from improved memory access | README.md |
| GEMM FP16 reaches the level of the vendor library on 4 GPUs (figure) | README.md |

## Techniques
1. **T.Pipelined** multistage asynchronous copy (examples/gemm/example_gemm.py)
2. **T.use_swizzle(panel_size=10)** L2 rasterization
3. **exp2 + a pre-multiplied log2e scale** online softmax
4. **TMA reduction atomic add** accumulates dQ/dK/dV tiles (example_gqa_bwd_tma_reduce.py): removes element-wise atomicAdd contention
5. Parallel autotuning, JIT shape specialization

## Verification
Each example is compared with a reference implementation by test_example_*.

## Sources
- https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/gemm/example_gemm.py
- https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/gemm/example_gemm_advanced_autotune.py
- https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/flash_attention/example_mha_fwd_bshd.py
- https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/flash_attention/example_gqa_bwd_tma_reduce.py
- https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/README.md
