# Reference document: How To Scale Your Model (jax-ml/scaling-book)
Source: https://jax-ml.github.io/scaling-book/ (repository jax-ml/scaling-book 173fb08; the repository record was written by another agent)
- bf16 matmul compute-bound condition: token batch > 240 (most TPUs). Generation-phase B_crit 120/240.
- To fill the MXU, weight dimensions in multiples of 256 (128 before v6e).
- v6e int8/int4 are 2x/4x over bf16, TPU7x fp8 2x.
- TPU spec table: v5p 96GiB HBM, 2.8e12 B/s, 4.59e14 bf16 FLOP/s; TPU7x 192GiB, 7.4e12 B/s, 2.31e15.
- Largest model with Adam + pure DP ≈ HBM/10 (v5p about 9B).
- FSDP/DP communication bound: per-device batch < 2550/M_X. TP: Y > M_Y·F/2550 (usually 8~16-way). Optimal FSDP X = sqrt(B/F · M_X/M_Y · N). FSDP+TP down to about 100 tokens per chip.
- Pure DP across pods needs a batch per pod ≥ 73k tokens.
- GPU: H100 intra-node 450GB/s (hard to exceed 370 in practice), inter-node 400GB/s, SHARP about 30% improvement measured, DP/ZeRO needs about 2500 tokens per GPU.
Connected techniques: per-chip-batch-comm-roofline, roofline-analysis, pad-to-multiple-bound-shapes
