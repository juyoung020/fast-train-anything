# Insights into DeepSeek-V3 (ISCA25, arXiv 2505.09343)
Source: https://arxiv.org/abs/2505.09343
- Training compute per token (4K): V2 155, V3 250 GFLOPS vs Qwen-72B 394, LLaMa-405B 2448.
- KV cache 70.272 KB/token (MLA).
- MPFT: $4.39k per endpoint vs $7.5k for FT3, up to 16,384 GPUs.
- Theoretical TPOT: 400G IB all-to-all 120.96 µs → 14.76 ms (about 67 tok/s); GB200 NVL72 6.72 µs → 0.82 ms (about 1,200 tok/s, unverified).
- FP8 accumulation is FP22 (13-bit mantissa): FP32 accumulation is recommended.
- Intra-/inter-node bandwidth about 4:1, 400G NIC effective about 40 GB/s. dispatch FP8, combine BF16.
- LogFMT: more accurate than E4M3/E5M2 at 8 bits, but not adopted because of 50~100% overhead fusing it into the all-to-all.
- MTP acceptance 80~90%, TPS 1.8x.
