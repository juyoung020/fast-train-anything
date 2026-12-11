# dask 워커에 시행을 비동기 제출, 첫 완료 시 다음 제안 (`async-parallel-trial-workers`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- 근거: [smac/runner/dask_runner.py · DaskParallelRunner.submit_trial](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/runner/dask_runner.py)
- 학습에 쓰는 법: GPU 마다 워커 1개를 두고 끝난 워커에 바로 새 설정을 넣어 길이가 다른 학습 시행의 대기 시간을 없앤다.
- 함정: 학습 데이터는 dask scatter 로 미리 뿌려야 매 시행 직렬화 비용이 없다

```
wait(self._pending_trials, return_when="FIRST_COMPLETED")
trial = self._client.submit(self._single_worker.run_wrapper, trial_info=trial_info, **dask_data_to_scatter)
```

