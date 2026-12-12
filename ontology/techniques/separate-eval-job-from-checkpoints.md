# 평가를 학습 잡 안(EveryNSteps) 또는 별도 잡(StandaloneEveryCheckpoint: 새 체크포인트마다 (`separate-eval-job-from-checkpoints`)

- 분류: `postprocessing-reduction`
- 병목: `gpu-idle`, `wallclock-eval-cost`
- 사용 저장소: 1개

다른 이름: 평가를 학습 잡 안(EveryNSteps) 또는 별도 잡(StandaloneEveryCheckpoint: 새 체크포인트마다, 느리면 중간 건너뜀)으로, 여러 평가는 job_group 으로 한 잡에

## 사례

### [google-research/kauldron](../../analyses/google-research__kauldron.md)

- 근거: [kauldron/evals/run_strategies.py · StandaloneEveryCheckpoint, job_group](https://github.com/google-research/kauldron/blob/b3b376acd02fce0270d53237e071e1cf65bf1d5a/kauldron/evals/run_strategies.py)
- 학습에 쓰는 법: 평가가 학습 가속기를 멈추지 않게

