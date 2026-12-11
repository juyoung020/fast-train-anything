# 단계 사이 큐 적체 / 하류 처리 용량 비율과 객체 저장소 예산으로 상류 작업 발행을 멈추는 역압 (`streaming-executor-backpressure`)

- 분류: `scheduling-batching`
- 병목: `dataloader-stall`, `load-imbalance`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [ray-project/ray](../../analyses/ray-project__ray.md)

- 근거: [python/ray/data/_internal/execution/backpressure_policy/downstream_capacity_backpressure_policy.py · DownstreamCapacityBackpressurePolicy](https://github.com/ray-project/ray/blob/d5ddf42d2454b176738348b1df578e07b4a57979/python/ray/data/_internal/execution/backpressure_policy/downstream_capacity_backpressure_policy.py), [python/ray/data/_internal/execution/backpressure_policy/resource_budget_backpressure_policy.py · ResourceBudgetBackpressurePolicy](https://github.com/ray-project/ray/blob/d5ddf42d2454b176738348b1df578e07b4a57979/python/ray/data/_internal/execution/backpressure_policy/resource_budget_backpressure_policy.py)
- 학습에 쓰는 법: 비동기 액터-학습자 구조에서 경험 큐가 학습자 처리 속도의 일정 배수를 넘으면 액터 수집을 멈춘다
- 함정: 역압이 없으면 빠른 상류(읽기)가 객체 저장소를 채워 디스크 스필 발생

```
"""To backpressure a given operator, use queue size build up / downstream capacity ratio.
This ratio represents the upper limit of buffering in object store between pipeline stages
to optimize for throughput."""
OBJECT_STORE_BUDGET_UTIL_THRESHOLD = env_float(..., 0.5)
```

