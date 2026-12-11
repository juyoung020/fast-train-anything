# (1x32) FP4 E2M1 블록을 (32x32) FP8 E4M3 블록으로 정보 손실 없이 재양자화(역전파의 전치 레이아웃용) (`lossless-fp4-to-fp8-requant`)

- 분류: `quantization`
- 병목: `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/TileKernels](../../analyses/deepseek-ai__TileKernels.md)

- 근거: [tile_kernels/quant/per_block_cast_lossless_kernel.py · per_block_cast_lossless](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/per_block_cast_lossless_kernel.py)
- 학습에 쓰는 법: FP4 순전파 텐서를 역전파 GEMM 용 FP8 로 BF16 복원 없이 바꾼다.
- 함정: in (1,32)/out (32,32) 만, num_tokens % 32 == 0.

