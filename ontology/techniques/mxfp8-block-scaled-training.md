# 블록 스케일 양자화 — MXFP8 은 32개마다 E8M0 스케일, NVFP4 는 16개마다 E4M3 스케일 + FP32 전역 스케일; scale=round_up(amax/vmax) (`mxfp8-block-scaled-training`)

- 분류: `low-precision-training`
- 병목: `compute-bound`, `memory-bandwidth`, `numerical-drift`, `tensor-core-underuse`
- 사용 저장소: 3개

다른 이름: FP8 레시피 — 지연 스케일(amax 이력) vs 현재 스케일, MXFP8 32블록 E8M0 / MXFP8 — 연속 32원소마다 E8M0(2의 거듭제곱) 스케일, 행·열 방향 양자화본을 모두 고정밀 입력에서 직접 만들어 이중 양자화 오차 방지 / 블록 스케일 양자화 — MXFP8 은 32개마다 E8M0 스케일, NVFP4 는 16개마다 E4M3 스케일 + FP32 전역 스케일; scale=round_up(amax/vmax)

## 사례

### [NVIDIA/TransformerEngine](../../analyses/NVIDIA__TransformerEngine.md)

- 근거: [transformer_engine/common/recipe/__init__.py · MXFP8BlockScaling](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/recipe/__init__.py), [transformer_engine/common/cast/mxfp8/quantize_mxfp8.cuh · quantize_mxfp8_kernel](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/cast/mxfp8/quantize_mxfp8.cuh)
- 학습에 쓰는 법: Blackwell 급에서 텐서별 스케일보다 이상치에 강한 블록 스케일 FP8 학습
- 함정: 행방향 양자화본을 전치해 열방향으로 쓰면 수치가 달라짐 — 전치본도 원본에서 따로 양자화
- 함정: 스케일 텐서는 GEMM 이 요구하는 스위즐 배치(swizzle.cuh)로 재배열 필요

```
Each group of 32 consecutive values is scaled together using their own scaling
factor. The type of the scaling factor is E8M0 ... equivalent to scaling by a power of 2.
... during the quantization both versions are computed from the high precision input
```

### [NVIDIA/cudnn-frontend](../../analyses/NVIDIA__cudnn-frontend.md)

- 근거: [docs/operations/BlockScaling.md · block_scale_quantize](https://github.com/NVIDIA/cudnn-frontend/blob/d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3/docs/operations/BlockScaling.md)
- 학습에 쓰는 법: Blackwell 에서 FP8/FP4 학습 GEMM 입력 준비.
- 함정: 블록 스케일 텐서와 그 전치는 수치가 달라 둘 다 고정밀에서 다시 양자화해야 한다

```
scale = quantize_round_up(amax(vals) / vmax_otype)
output = quantize_round_to_even(vals / scale)
```

### [ref/nvidia](../../analyses/ref__nvidia.md)

- 근거: [https://developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training/ · FP8 recipes](https://github.com/ref/nvidia/blob/0000000000000000000000000000000000000000/https://developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training/)
- 효과: claim: 대규모 MoE 에서 FP8 종단 10-25%, FP8 활성 저장으로 ~16 GB(12%) 절약; source: https://arxiv.org/html/2603.07685v2; conditions: ''
- 학습에 쓰는 법: Hopper는 텐서 스케일, Blackwell은 MXFP8.
- 함정: 지연 스케일은 순간 스파이크가 이력을 오염

