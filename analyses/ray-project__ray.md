# ray-project/ray (Ray Data 실행기) 분석

커밋 d5ddf42d2454b176738348b1df578e07b4a57979 · relevance partial · 범위: python/ray/data/_internal/execution, logical/rules

## 기법
- **역압 (streaming-executor-backpressure)**: 하류 용량 대비 큐 적체 비율, 객체 저장소 예산 사용률 0.5 임계값.
- **map 융합 (operator-fusion-map-chain)**: 연속 map 을 한 작업으로 → 중간 직렬화 제거.
- **순위 기반 연산자 선택 (throughput-ranked-op-selection)**: 자격 연산자 중 순위 최소를 골라 작업 발행.

## 학습에 쓰는 법
비동기 RL 의 경험 큐 역압, 전처리 단계 융합.

## 출처
- https://github.com/ray-project/ray/blob/d5ddf42d2454b176738348b1df578e07b4a57979/python/ray/data/_internal/execution/backpressure_policy/downstream_capacity_backpressure_policy.py
- https://github.com/ray-project/ray/blob/d5ddf42d2454b176738348b1df578e07b4a57979/python/ray/data/_internal/logical/rules/operator_fusion.py
- https://github.com/ray-project/ray/blob/d5ddf42d2454b176738348b1df578e07b4a57979/python/ray/data/_internal/execution/streaming_executor_state.py
