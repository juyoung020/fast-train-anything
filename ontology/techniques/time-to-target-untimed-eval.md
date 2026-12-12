# 목표 도달 시간 측정 — 스텝마다 cuda.synchronize 후 시각(DDP 는 랭크 간 시각 동기) (`time-to-target-untimed-eval`)

- 분류: `measurement`
- 병목: `measurement-error`, `postprocessing-cost`
- 사용 저장소: 1개

다른 이름: 목표 도달 시간 측정 — 스텝마다 cuda.synchronize 후 시각(DDP 는 랭크 간 시각 동기), 평가는 eval_period 마다 시간 밖, prepare_for_eval 은 시간 안

## 사례

### [mlcommons/algorithmic-efficiency](../../analyses/mlcommons__algorithmic-efficiency.md)

- 근거: [submission_runner.py · _get_time_ddp](https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/submission_runner.py), [submission_runner.py · train_once](https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/submission_runner.py)
- 학습에 쓰는 법: 학습 가속 주장을 '같은 목표 지표 도달 벽시계'로, 평가·로그를 분리해 보고.
- 함정: 평가 전 가중치 평균 교체(Schedule-Free eval 등)는 prepare_for_eval 로 시간에 포함 — 후처리를 '공짜'로 만드는 꼼수 차단
- 함정: _reset_cuda_mem(cublas workspace 비움·gc·empty_cache) 를 단계 사이에 호출해 측정 간 메모리 간섭 제거
- 함정: 매 스텝 synchronize 는 측정 정확도용 — 실제 학습 코드에선 비용

```
def _get_time_ddp():
    torch.cuda.synchronize(); t = time.time()
    return sync_ddp_time(t, DEVICE)
train_state['accumulated_submission_time'] += (train_step_end_time - train_state['last_step_end_time'])
if (train_step_end_time - train_state['last_eval_time']) >= workload.eval_period_time_sec ...:
    optimizer_state, model_params, model_state = prepare_for_eval(...)   # timed
```

