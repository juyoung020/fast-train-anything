# Insights into DeepSeek-V3 (ISCA25, arXiv 2505.09343)
출처: https://arxiv.org/abs/2505.09343
- 토큰당 학습 계산(4K): V2 155, V3 250 GFLOPS vs Qwen-72B 394, LLaMa-405B 2448.
- KV 캐시 70.272 KB/토큰(MLA).
- MPFT: 엔드포인트당 $4.39k vs FT3 $7.5k, 최대 16,384 GPU.
- 이론 TPOT: 400G IB all-to-all 120.96 µs → 14.76 ms(약 67 tok/s); GB200 NVL72 6.72 µs → 0.82 ms(약 1,200 tok/s, 미검증).
- FP8 누적은 FP22(가수 13비트) — FP32 누적 권고.
- 노드 내/간 대역 약 4:1, 400G NIC 실효 약 40 GB/s. dispatch FP8, combine BF16.
- LogFMT: 8비트로 E4M3/E5M2 보다 정확하나 all-to-all 융합 50~100% 오버헤드로 미채택.
- MTP 수락 80~90%, TPS 1.8배.
