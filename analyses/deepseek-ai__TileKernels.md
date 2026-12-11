# deepseek-ai/TileKernels — TileLang 학습·추론 커널
같은 Python API 로 NVIDIA(SM90/SM100)·Ascend 자동 선택. 수치 주장은 "대부분 하드웨어 계산/대역 한계 근처"뿐.
- **fused-swiglu-per-token-quant**: SwiGLU fwd/bwd 에 per-token(1x32) FP8 캐스트, topk 가중치·routed scaling, 클램프 카운트까지 융합(`swiglu_forward_and_per_token_cast_impl`).
- **value-hash-stochastic-rounding**: 값 4개 비트 × 상수 + 위치 → xorshift-곱 해시로 반올림 비트. RNG 상태 없음, 결정적.
- **lossless-fp4-to-fp8-requant**: (1,32) E2M1 → (32,32) E4M3, 역전파 전치용.
- **register-resident-sinkhorn**: mHC 혼합행렬 Sinkhorn 을 fragment 에서 반복(`T.serial(repeat-1)` 행/열 정규화).
- mHC multilayer recompute(여러 층 재계산 커널), Engram 게이트 fwd/bwd(+RMSNorm 융합), MoE top-k 게이트 fwd/bwd, per-block/channel/token 캐스트, TMA 정렬 열우선 스케일·packed UE8M0 옵션.
- `T.pdl_sync()` 로 PDL.
검증: tile_kernels/torch 참조 구현과 pytest(TK_TEST_LEVEL), --run-benchmark.
출처: https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/stochastic_rounding.py , https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/sinkhorn_cuda.py
