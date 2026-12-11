# 남은 시간 예산을 내부 솔버에 전달 (`time-budget-propagation`)

- 분류: `convergence-control`
- 병목: `tail-latency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- 근거: [src/MultiObjectiveAlgorithms.jl · _check_premature_termination](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/MultiObjectiveAlgorithms.jl)
- 학습에 쓰는 법: HPO·평가 루프에서 전체 예산을 하위 작업에 남은 만큼만 넘겨 마지막 작업이 예산을 넘지 않게 한다.
- 함정: 부분 결과만 반환되므로 상태 코드를 반드시 확인

```
time_remaining = time_limit - (time() - model.start_time)
if time_remaining <= 0 ... return MOI.TIME_LIMIT
MOI.set(model.inner, MOI.TimeLimitSec(), time_remaining)
```

