# NVFP4로 대부분 학습하고 막판(HEALING_ITER) FP8/MXFP8로 바꿔 품질 회복 (`low-precision-then-heal`)

- 분류: `low-precision-training`
- 병목: `compute-bound`, `numerical-drift`, `tensor-core-underuse`
- 사용 저장소: 1개

## 사례

### [mlcommons/training_results_v6.0](../../analyses/mlcommons__training_results_v6.0.md)

- 근거: [NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/callback_nvfp4.py · NVFP4Callback._healing_setup](https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/callback_nvfp4.py), [NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/config_GB300_2x4x1xtp1pp1cp1_fp4.sh · HEALING_ITER=350, HEALING_PRECISION](https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/config_GB300_2x4x1xtp1pp1cp1_fp4.sh)
- 학습에 쓰는 법: 정책 학습 초중반은 저정밀로 빠르게, 수렴 구간만 높은 정밀도로 바꾸는 단계별 정밀도 스케줄
- 함정: 랜덤 하다마드 회전(RHT)·2D 양자화를 끈 설정 — 모델·단계마다 재확인 필요
- 함정: 사전 양자화 모델(PRE_QUANTIZED_MODEL)로 시작 비용 절감

```
export MAX_STEPS=550
export HEALING_ITER=350
export FP4_RECIPE="nvfp4"
export NVTE_NVFP4_DISABLE_RHT=1
export NVTE_NVFP4_DISABLE_2D_QUANTIZATION=1
export HEALING_PRECISION="FP8_DS" # Options: FP8_DS, MXFP8
```

