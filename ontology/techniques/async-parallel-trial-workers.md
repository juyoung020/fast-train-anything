# 다중 프로세스 생산자 워커가 공유 큐에서 인덱스를 가져가 실행(Manager Lock·Event) (`async-parallel-trial-workers`)

- 분류: `cpu-parallel`
- 병목: `gpu-idle`, `load-imbalance`, `straggler`, `wallclock-eval-cost`
- 사용 저장소: 5개

다른 이름: ask/tell 정상상태 병렬 — 끝난 작업마다 즉시 새 제안(batch_mode=False), 또는 n개 묶음 대기 / dask 워커에 시행을 비동기 제출, 첫 완료 시 다음 제안 / n_jobs 병렬 시도 + JournalFileBackend 저장소로 여러 프로세스가 한 스터디 공유, max_total_trials 상한 / n_jobs 스레드 풀 + FIRST_COMPLETED 대기로 끝난 자리만 채우는 병렬 시행 / 다중 프로세스 생산자 워커가 공유 큐에서 인덱스를 가져가 실행(Manager Lock·Event)

## 사례

### [DLR-RM/rl-baselines3-zoo](../../analyses/DLR-RM__rl-baselines3-zoo.md)

- 근거: [rl_zoo3/exp_manager.py · optuna.storages.JournalStorage(JournalFileBackend) / study.optimize(n_jobs=...) / max_total_trials](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/exp_manager.py)
- 학습에 쓰는 법: 여러 터미널·노드에서 같은 저널 파일로 HPO 를 분산 실행(DB 서버 불필요).
- 함정: 워커 여러 개면 (max_total_trials + 워커 수)까지 시도가 될 수 있다는 주석

### [RocketPy-Team/RocketPy](../../analyses/RocketPy-Team__RocketPy.md)

- 근거: [rocketpy/simulation/monte_carlo.py · __run_in_parallel (multiprocess.Process × n_workers, manager.Lock, _SimMonitor)](https://github.com/RocketPy-Team/RocketPy/blob/d703905101a7019ef54cc455af28d2dcff6b5dc2/rocketpy/simulation/monte_carlo.py)
- 학습에 쓰는 법: 길이가 다른 시뮬을 동적 큐로 나눠 부하를 맞춘다.
- 함정: 최소 2 워커, cpu_count 초과 시 잘라냄

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- 근거: [smac/runner/dask_runner.py · DaskParallelRunner.submit_trial](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/runner/dask_runner.py)
- 학습에 쓰는 법: GPU 마다 워커 1개를 두고 끝난 워커에 바로 새 설정을 넣어 길이가 다른 학습 시행의 대기 시간을 없앤다.
- 함정: 학습 데이터는 dask scatter 로 미리 뿌려야 매 시행 직렬화 비용이 없다

```
wait(self._pending_trials, return_when="FIRST_COMPLETED")
trial = self._client.submit(self._single_worker.run_wrapper, trial_info=trial_info, **dask_data_to_scatter)
```

### [facebookresearch/nevergrad](../../analyses/facebookresearch__nevergrad.md)

- 근거: [nevergrad/optimization/base.py · Optimizer.minimize](https://github.com/facebookresearch/nevergrad/blob/25945f4b5b2bf9e5e9c966104eb06673a59d4798/nevergrad/optimization/base.py)
- 학습에 쓰는 법: 길이가 제각각인 시뮬 평가를 워커가 놀지 않게 채운다.
- 함정: 제약 위반 함수 평가는 병렬화되지 않음(코드 TODO 주석)
- 함정: docstring: 평가(벤치) 목적이면 batch_mode=True 가 낫다(재현성)

```
if not batch_mode or not self._running_jobs:
    new_sugg = max(0, min(remaining_budget, self.num_workers - len(self._running_jobs)))
    for _ in range(new_sugg):
        args = self.ask()
        self._running_jobs.append((args, executor.submit(objective_function, *args.args, **args.kwargs)))
```

### [optuna/optuna](../../analyses/optuna__optuna.md)

- 근거: [optuna/study/_optimize.py · _optimize](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/study/_optimize.py)
- 학습에 쓰는 법: 길이가 제각각인 학습 시행을 배치 단위로 기다리지 않고 빈 슬롯마다 바로 새 시행 투입.
- 함정: 스레드라 파이썬 목적함수는 GIL 에 묶임 — GPU/외부 프로세스 학습 호출일 때만 의미, 아니면 프로세스·노드 단위로 저장소 공유
- 함정: gc_after_trial 로 시행마다 gc.collect — 메모리 누수 대응이지만 비용 있음

```
with ThreadPoolExecutor(max_workers=n_jobs) as executor:
    if len(futures) >= n_jobs:
        completed, futures = wait(futures, return_when=FIRST_COMPLETED)
```

