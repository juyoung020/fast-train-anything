# 직전 실행 시간으로 min_time×1.4를 채울 반복 수를 예측, 짧으면 10배씩 키움 (`adaptive-iteration-count`)

- 분류: `measurement`
- 병목: `measurement-error`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [google/benchmark](../../analyses/google__benchmark.md)

- 근거: [src/benchmark_runner.cc · BenchmarkRunner::PredictNumItersNeeded, ShouldReportIterationResults](https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/src/benchmark_runner.cc)
- 학습에 쓰는 법: 학습 스텝·커널 벤치도 고정 횟수 대신 목표 시간까지 반복 수를 자동 결정
- 함정: 워밍업 단계는 min_warmup_time으로 별도 적용 후 반복 수 다시 예측
- 함정: 반복 상한 1e12

```
double multiplier = GetMinTimeToApply() * 1.4 / std::max(i.seconds, 1e-9);
const bool is_significant = (i.seconds / GetMinTimeToApply()) > 0.1;
multiplier = is_significant ? multiplier : 10.0;
... i.seconds >= GetMinTimeToApply() || (real_time_used >= 5 * GetMinTimeToApply())
```

