# mlcommons/training_results_v6.0

## 개요
MLPerf Training v6.0(2026-05) 제출물. 제출사별 `benchmarks/<bench>/implementations/<impl>`(코드·설정), `results/<system>/<bench>/result_N.txt`(mllog), `systems/<system>.json`. 업계 최상급 학습 최적화의 "실제 설정값"을 볼 수 있는 곳. 깊이 읽은 것: NVIDIA llama2_70b_lora(NeMo/Megatron-Core).

## 속도 주장
| 값 | 조건 | 출처 |
|---|---|---|
| 5.55분(run_start→run_stop) | 8×GB300, llama2-70B LoRA, eval loss 0.925, samples 3072 | NVIDIA/results/theia_ngpu8_ngc26.04_nemo/llama2_70b_lora/result_0.txt (단일 실행에서 계산) |

## 기법
### NVFP4 → FP8 치유 (`low-precision-then-heal`)
`config_GB300_2x4x1xtp1pp1cp1_fp4.sh`: MAX_STEPS 550 중 HEALING_ITER 350부터 FP8 DelayedScaling(amax history 4, max) 또는 MXFP8. `callback_nvfp4.py`가 TE 레시피를 바꿔 끼움. RHT·2D 양자화 끔, 사전 양자화 모델.
### 가짜 배치 워밍업 (`synthetic-warmup-zero-lr`)
```python
group["betas"] = [1.0, 1.0]; group["bias_correction"] = False; group["lr"] = 0.0
scheduler_state = context.scheduler.state_dict()
... 5 train steps + 5 val steps on synthetic batch ...
context.scheduler.load_state_dict(scheduler_state)
```
그래프 캡처·커널 선택·메모리 할당을 측정 시작 전에 끝낸다.
### 전체 이터 CUDA Graph (`cuda-graph-capture`)
`FullCudaGraphWrapper`, `MCORE_CUDA_GRAPH=1`.
### TP 통신 겹침·NCCL 고정 (`collective-matmul-ring-overlap`)
`MC_TP_OVERLAP_AG/RS/RS_DGRAD`, `NCCL_MIN_CTAS=32`, `NCCL_NVLS_ENABLE=1`, `TORCH_NCCL_HIGH_PRIORITY=1`, `CUDA_DEVICE_MAX_CONNECTIONS=1`. 그 외 `FUSED_SINGLE_QKV_ROPE=1`, cuDNN 정규화(`NVTE_NORM_FWD_USE_CUDNN`), FP8 어텐션(`FP8_DPA`).
### 측정 환경 고정 (`system-state-pinning-for-bench`)
`run.sub`: drop_caches, `nvidia-smi -lgc`, vboost, topo 기록, NEXP 반복.

## 반면교사
단일 실행으로 판단 금지 — 10회 로그 제출.

## 출처
- https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/callback_warmup.py
- https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/callback_nvfp4.py
- https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/config_common.sh
- https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/run.sub
- https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/results/theia_ngpu8_ngc26.04_nemo/llama2_70b_lora/result_0.txt
