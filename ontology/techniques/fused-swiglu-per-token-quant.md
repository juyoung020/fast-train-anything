# MoE 전문가 SwiGLU 를 계산하면서 바로 per-token(1x32) FP8 양자화·topk 가중치 곱·클램프 계수까지 한 커널에서(역전파도 융합) (`fused-swiglu-per-token-quant`)

- 분류: `kernel-fusion`
- 병목: `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/TileKernels](../../analyses/deepseek-ai__TileKernels.md)

- 근거: [tile_kernels/quant/swiglu_forward_kernel.py · swiglu_forward_and_per_token_cast_impl](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/swiglu_forward_kernel.py), [tile_kernels/quant/swiglu_backward_kernel.py · swiglu_backward](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/swiglu_backward_kernel.py)
- 학습에 쓰는 법: FP8 MoE 학습에서 활성 → BF16 저장 → 양자화 왕복을 없앤다.

