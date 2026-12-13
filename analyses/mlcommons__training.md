# mlcommons/training

## Overview
A collection of reference implementations for MLPerf Training. Targets v6.1: flux.1 (torchtitan), llama3.1-8B (NeMo), llama2-70B LoRA, gpt-oss-20B (Primus), DeepSeek-V3 671B (NeMo), Qwen3.5-397B GRPO (NeMo-RL), DLRM-v4 HSTU. The README itself states "not optimized, not for measuring real performance": the value is in the **measurement protocol**.

## Techniques
- `matched-accuracy-benchmark`: time to target quality. llama2 LoRA uses `--target_eval_loss 0.925` and `eval_steps 48`, RUN_STOP success on reaching it, and fail if max_steps is exceeded.
- `reference-convergence-points`: `*/rcp_logs/<GBS>/seed*.log`: convergence records of several seeds per batch size. If a submitted convergence is much faster than this distribution, it is suspicious.
- `structured-run-event-log`: mllog keys (INIT_START, RUN_START, EVAL_ACCURACY, RUN_STOP) + `samples_count`.
- `dataset-checksum-verify`: verify_dataset.sh + md5/sha256 lists.

## Use in training
Judge RL improvements by "wall-clock time to the target return, several seeds" too. This filters out changes that raise throughput but slow convergence.

## Sources
- https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/README.md
- https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/llama2_70b_lora/scripts/mlperf_logging_utils.py
- https://github.com/mlcommons/training/tree/e309244f7f81ecb00da434cae98355a73fc50ff0/recommendation/rcp_logs
