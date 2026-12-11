# 시행별 heartbeat 스레드 — 끊긴 시행을 FAIL 로 바꿔 재시도·샘플링 왜곡 방지 (`heartbeat-zombie-trial-recovery`)

- 분류: `hyperparameter-optimization`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [optuna/optuna](../../analyses/optuna__optuna.md)

- 근거: [optuna/study/_optimize.py · _run_trial](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/study/_optimize.py), [optuna/storages/_heartbeat.py · get_heartbeat_thread](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/storages/_heartbeat.py)
- 학습에 쓰는 법: 선점형 클러스터에서 죽은 학습 작업이 RUNNING 으로 남아 constant liar 를 왜곡하지 않게.

