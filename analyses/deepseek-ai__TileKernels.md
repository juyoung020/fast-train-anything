# deepseek-ai/TileKernels — TileLang training and inference kernels
Automatically selects NVIDIA (SM90/SM100) or Ascend through the same Python API. The only numeric claim is "mostly near hardware compute/bandwidth limits".
- **fused-swiglu-per-token-quant**: fuses per-token (1x32) FP8 casting, topk weights, routed scaling and even clamp counts into SwiGLU fwd/bwd (`swiglu_forward_and_per_token_cast_impl`).
- **value-hash-stochastic-rounding**: the bits of 4 values × constant + position → an xorshift-multiply hash gives the rounding bits. No RNG state, deterministic.
- **lossless-fp4-to-fp8-requant**: (1,32) E2M1 → (32,32) E4M3, for backward transposition.
- **register-resident-sinkhorn**: the Sinkhorn of the mHC mixing matrix iterates in fragments (`T.serial(repeat-1)` row/column normalization).
- mHC multilayer recompute (a kernel that recomputes several layers), Engram gate fwd/bwd (+RMSNorm fusion), MoE top-k gate fwd/bwd, per-block/channel/token casts, TMA-aligned column-major scales and a packed UE8M0 option.
- PDL with `T.pdl_sync()`.
Verification: tile_kernels/torch reference implementation and pytest (TK_TEST_LEVEL), --run-benchmark.
Source: https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/stochastic_rounding.py , https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/sinkhorn_cuda.py
