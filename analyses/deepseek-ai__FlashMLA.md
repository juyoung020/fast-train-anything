# deepseek-ai/FlashMLA analysis

## Overview
DeepSeek's MLA attention kernel (currently SM100/Ascend, sparse, FP8/FP4 KV). It is for inference rather than training, but the deep-dive document shows the process "judge the bottleneck by roofline → redesign the schedule" with equations, so it is valuable as material on kernel design methodology. Commit read `98cea92`.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| 660 TFlops, 80% tensor core (versus throttled rating), 3 TB/s | docs/20250422-new-kernel-deep-dive.md | H800, earlier commit |
| Fused kernel prefill 1460 / decode 950 TFlops | README.md | B200 |
| Sparse prefill 1350, decode 1024 TFlops | README.md | B200 |

## Techniques
1. **Roofline judgment**: FLOP/byte ≈ h_q·s_q; with the H800 throttled rating of 865 TFlops / 3.35 TB/s, h_q·s_q ≥ 128 is compute-bound.
2. **Seesaw schedule**: the 64×512 output exceeds one warpgroup's registers (32768), so it is split left and right, two KV blocks are processed alternately by two warpgroups, and the scale-correction order is aligned (equivalent to online softmax). 5~15% improvement when compute-bound, about 2% loss when memory-bound.
3. **Fine-grained TMA-GEMM**: a 64×576 block is split into 9 TMA tiles of 64×64 → a GEMM is started per piece.
4. **EVICT_FIRST cache hint**: improves the L2 hit rate (experimental).
5. **PDL**: overlaps the split-KV kernel and the combine kernel.
6. **Tile scheduler**: assigns requests and blocks to SMs in a balanced way.
7. **Pre- and post-processing fusion**: Q-norm, RoPE, attention, O-RoPE and FP8 cast in a single kernel.

## Verification and measurement
`tests/test-*.py` compares against the reference and prints TFlops.

## Anti-patterns
- The compute-bound optimization (seesaw) slightly loses in memory-bound settings → kernel branching per configuration is needed.

## Use in training
Before kernel design compute the arithmetic intensity → if compute-bound, overlap CUDA cores and tensor cores; if memory-bound, reduce bytes. Fuse small pre- and post-processing into the main kernel, and use PDL for consecutive kernels.

## Sources
- https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md
- https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md
- https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp
