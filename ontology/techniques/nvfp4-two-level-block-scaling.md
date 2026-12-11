# NVFP4 — 16원소 블록 E4M3 스케일 + 텐서 FP32 전역 스케일 2단, 가중치는 16x16 2D 블록 스케일(전치해도 같은 스케일) (`nvfp4-two-level-block-scaling`)

- 분류: `tensor-cores`
- 병목: `memory-bandwidth`, `numerical-drift`, `tensor-core-underuse`
- 사용 저장소: 2개

다른 이름: FP4 MMA(m16n16k64)용 마이크로스케일 — 활성·가중치 그룹 스케일을 워프 레인 배치에 맞춰 uint32 에 4x32 묶음으로 패킹 / NVFP4 — 16원소 블록 E4M3 스케일 + 텐서 FP32 전역 스케일 2단, 가중치는 16x16 2D 블록 스케일(전치해도 같은 스케일)

## 사례

### [NVIDIA/TransformerEngine](../../analyses/NVIDIA__TransformerEngine.md)

- 근거: [transformer_engine/common/recipe/__init__.py · NVFP4BlockScaling](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/recipe/__init__.py), [transformer_engine/common/cast/nvfp4/quantize_transpose_nvfp4.cuh · quantize_transpose_nvfp4_kernel](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/cast/nvfp4/quantize_transpose_nvfp4.cuh)
- 학습에 쓰는 법: FP4 학습·RL 후학습에서 가중치 2D 블록 스케일로 순·역전파 가중치 일관성 유지
- 함정: 4over6(블록마다 4·6 매핑 후보 중 오차 작은 쪽)는 RL·후학습용, RHT 와 함께 쓰는 사전학습 경로는 미구현

```
In level 1, each group of 16 consecutive values is scaled together using their own scaling
factor. The type of the scaling factor is E4M3 ... In level 2, a global per tensor FP32 scaling factor
- For weight tensors a variant of the NVFP4 quantization is used, where a single scaling factor is shared by a 2D block of 16x16 elements.
```

### [nunchux-ai/nunchaku](../../analyses/nunchux-ai__nunchaku.md)

- 근거: [src/kernels/zgemm/gemm_w4a4.cuh · mma_fp4 / packed_amscale_t](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/kernels/zgemm/gemm_w4a4.cuh)
- 효과: claim: RTX 5090 NVFP4 가 BF16 대비 약 3배; source: README.md; conditions: FLUX
- 학습에 쓰는 법: Blackwell 소비자 GPU 에서 FP4 텐서코어 활용
- 함정: FP4 미지원 GPU 에서는 trap_no_fp4 로 중단

```
// micro-scales for FP4 MMA
// each uint32_t is a 4*32 matrix of scales (for MMA of 64*32)
```

