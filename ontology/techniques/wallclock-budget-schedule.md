# 남은 시간 예산에 맞춰 단계 크기 키우기 (`wallclock-budget-schedule`)

- 분류: `convergence-control`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- 근거: [smcpy/smc/samplers.py · FixedTimeSampler.optimize_step](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/samplers.py), [smcpy/smc/samplers.py · MaxStepSampler](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/samplers.py)
- 학습에 쓰는 법: 정해진 학습 시간 안에 끝나야 하는 스윕·보정에서 남은 시간으로 스케줄을 압축
- 함정: 직전 단계 시간으로 다음 단계 시간을 외삽 — 단계별 비용이 크게 변하면 예산 초과

```
estimated_two_step_future_time = 2 * (self.prev_time_step) + self._time_history[-1]
if estimated_two_step_future_time >= self.final_time:
    return 1
```

