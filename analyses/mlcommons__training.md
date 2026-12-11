# mlcommons/training

## 개요
MLPerf Training 기준 구현 모음. v6.1 대상: flux.1(torchtitan), llama3.1-8B(NeMo), llama2-70B LoRA, gpt-oss-20B(Primus), DeepSeek-V3 671B(NeMo), Qwen3.5-397B GRPO(NeMo-RL), DLRM-v4 HSTU. README가 직접 "최적화되지 않음, 실제 성능 측정용 아님"이라 밝힘 — 가치는 **측정 규약**에 있다.

## 기법
- `matched-accuracy-benchmark`: 목표 품질까지 시간. llama2 LoRA는 `--target_eval_loss 0.925`, `eval_steps 48`, 도달 즉시 RUN_STOP success, max_steps 초과면 fail.
- `reference-convergence-points`: `*/rcp_logs/<GBS>/seed*.log` — 배치 크기별 시드 여러 개 수렴 기록. 제출 수렴이 이 분포보다 너무 빠르면 의심.
- `structured-run-event-log`: mllog 키(INIT_START, RUN_START, EVAL_ACCURACY, RUN_STOP)+`samples_count`.
- `dataset-checksum-verify`: verify_dataset.sh + md5/sha256 목록.

## 학습에 쓰는 법
RL 개선도 "목표 리턴까지 벽시계 시간, 시드 여러 개"로 판정. 처리량↑·수렴↓ 변경을 걸러낸다.

## 출처
- https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/README.md
- https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/llama2_70b_lora/scripts/mlperf_logging_utils.py
- https://github.com/mlcommons/training/tree/e309244f7f81ecb00da434cae98355a73fc50ff0/recommendation/rcp_logs
