# INIT_START·RUN_START·EVAL_ACCURACY·RUN_STOP을 samples_count와 함께 표준 키로 기록 (`structured-run-event-log`)

- 분류: `measurement`
- 병목: `developer-time`, `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mlcommons/training](../../analyses/mlcommons__training.md)

- 근거: [llama2_70b_lora/scripts/mlperf_logging_utils.py · LoraLogger.start, LoraLogger.end, LoraLogger.event](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/llama2_70b_lora/scripts/mlperf_logging_utils.py)
- 학습에 쓰는 법: 학습 로그를 표준 이벤트로 남기면 실행 간 시간 분해(초기화·학습·평가)와 자동 검사가 쉬움
- 함정: 초기화(모델 로드·컴파일)는 INIT 구간으로 분리되어 RUN 시간에서 빠짐 — 규칙상 허용 범위 확인 필요

