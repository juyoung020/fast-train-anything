# DLR-RM/rl-baselines3-zoo 분석

- 커밋 d802099afb5ad62f75a0336e922416316162c07c / 별 2.9k / MIT / relevance: core

## 개요
SB3 학습·평가·HPO 프레임워크. 환경별 튜닝된 YAML, `train.py --optimize` 로 Optuna 탐색, 사전학습 에이전트와 대규모 벤치 로그.

## 속도 주장
없음(벤치는 점수 위주).

## 기법
1. **Optuna 가지치기 HPO** (`exp_manager.py`): TPE(multivariate, n_startup_trials), Random, AutoSampler; Median(n_warmup_steps=n_evaluations//3) / SuccessiveHalving(reduction 4). `TrialEvalCallback` 이 주기 평가로 report/should_prune.
2. **재매개화 탐색 공간** (`hyperparams_opt.py`): 1-γ, 1-λ 로그, n_steps·batch_size 2^k.
3. **병렬 시도 + 저널 저장소**: `JournalFileBackend` 파일 하나로 다중 프로세스 공유, `max_total_trials`.
4. **벡터 환경 선택**: Dummy 기본(Subproc 은 대부분 이득 없고 메모리 과다, 코드 주석).
5. **수집·학습 병렬 스레드** (`ParallelTrainCallback`, SAC/TQC).
6. **스레드 수 제어** (`--num-threads`).
7. **VecNormalize 통계 저장**.

## 학습에 쓰는 법
HPO 는 가지치기 + 로그 재매개화 + 저널 분산. 가벼운 환경은 단일 프로세스 벡터화. 오프폴리시는 수집·갱신 겹치기. CPU 동시 실험은 스레드 제한.

## 출처
- https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/exp_manager.py
- https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/callbacks.py
- https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/hyperparams_opt.py
- https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/train.py
