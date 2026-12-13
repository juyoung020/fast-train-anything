# mit-han-lab/llm-awq — the original AWQ implementation + TinyChat

## Speed claims
| Claim | Device |
|---|---|
| W4A16 is 2.7x faster than FP16 | RTX 4090, LLaMA-3-8B |
| 2.9x | Jetson Orin |

## Techniques
1. **Activation-aware scale search** (`awq/quantize/auto_scale.py`): s = x_max^α, α∈{0, 0.05, …, 0.95}, normalization s/sqrt(max·min), minimizing block-output MSE. The scale is absorbed into the preceding LayerNorm/fc (zero inference cost).
2. **W4A16 GEMV** (`quantization_new/gemv/gemv_cuda.cu`): kInterleave=4 row interleave, 32 int4 loaded with a float4, dequantized with scale·scaled_zero, only the 16·8·1 stages of `__shfl_xor_sync` are used to reduce partial sums of the same output row, and finished in shared memory.

## Use in training
- Low-bit policy deployment: calibrate with rollout observations.

## Sources
- https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py
- https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/kernels/csrc/quantization_new/gemv/gemv_cuda.cu
- https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/README.md
