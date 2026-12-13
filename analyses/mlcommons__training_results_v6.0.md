# mlcommons/training_results_v6.0

## Overview
MLPerf Training v6.0 (2026-05) submissions. Per submitter `benchmarks/<bench>/implementations/<impl>` (code, configuration), `results/<system>/<bench>/result_N.txt` (mllog), `systems/<system>.json`. A place to see the "real settings" of top-tier industry training optimization. Read in depth: NVIDIA llama2_70b_lora (NeMo/Megatron-Core).

## Speed claims
| Value | Condition | Source |
|---|---|---|
| 5.55 min (run_start→run_stop) | 8×GB300, llama2-70B LoRA, eval loss 0.925, samples 3072 | NVIDIA/results/theia_ngpu8_ngc26.04_nemo/llama2_70b_lora/result_0.txt (computed from a single run) |

## Techniques
### NVFP4 → FP8 healing (`low-precision-then-heal`)
`config_GB300_2x4x1xtp1pp1cp1_fp4.sh`: of MAX_STEPS 550, from HEALING_ITER 350, FP8 DelayedScaling (amax history 4, max) or MXFP8. `callback_nvfp4.py` swaps in the TE recipe. RHT and 2D quantization off, pre-quantized model.
### Fake-batch warm-up (`synthetic-warmup-zero-lr`)
```python
group["betas"] = [1.0, 1.0]; group["bias_correction"] = False; group["lr"] = 0.0
scheduler_state = context.scheduler.state_dict()
... 5 train steps + 5 val steps on synthetic batch ...
context.scheduler.load_state_dict(scheduler_state)
```
Graph capture, kernel selection and memory allocation are finished before measurement starts.
### Whole-iteration CUDA Graph (`cuda-graph-capture`)
`FullCudaGraphWrapper`, `MCORE_CUDA_GRAPH=1`.
### TP communication overlap and NCCL pinning (`collective-matmul-ring-overlap`)
`MC_TP_OVERLAP_AG/RS/RS_DGRAD`, `NCCL_MIN_CTAS=32`, `NCCL_NVLS_ENABLE=1`, `TORCH_NCCL_HIGH_PRIORITY=1`, `CUDA_DEVICE_MAX_CONNECTIONS=1`. Also `FUSED_SINGLE_QKV_ROPE=1`, cuDNN normalization (`NVTE_NORM_FWD_USE_CUDNN`), FP8 attention (`FP8_DPA`).
### Pinning the measurement environment (`system-state-pinning-for-bench`)
`run.sub`: drop_caches, `nvidia-smi -lgc`, vboost, topology recording, NEXP repetitions.

## Anti-patterns
Do not judge from a single run: submit 10 logs.

## Sources
- https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/callback_warmup.py
- https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/callback_nvfp4.py
- https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/config_common.sh
- https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/run.sub
- https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/results/theia_ngpu8_ngc26.04_nemo/llama2_70b_lora/result_0.txt
