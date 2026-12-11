# 매 제어 주기 RK4+제어 알고리즘 실행 시간(µs)을 측정해 로그 (`per-step-exec-time-logging`)

- 분류: `diagnose`
- 병목: `tail-latency`
- 사용 저장소: 1개

## 사례

### [andrealaffly/ACSL-flightstack](../../analyses/andrealaffly__ACSL-flightstack.md)

- 근거: [src/control/control_callback.cpp · start_time_rk4_integration / setAlgorithmExecutionTimeMicroseconds](https://github.com/andrealaffly/ACSL-flightstack/blob/8e90bea79aaec3d81aa659b01833116d90f6193d/src/control/control_callback.cpp)
- 학습에 쓰는 법: 실시간 정책 추론·제어 루프의 주기별 지연을 상시 기록해 꼬리 지연을 본다.

```
auto duration_time_rk4_integration = std::chrono::duration_cast<std::chrono::microseconds>(
  end_time_rk4_integration - start_time_rk4_integration);
control_->setAlgorithmExecutionTimeMicroseconds(duration_time_rk4_integration);
```

