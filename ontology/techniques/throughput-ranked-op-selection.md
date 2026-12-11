# 자원·역압 조건을 통과한 연산자 중 순위 함수로 다음에 작업을 띄울 연산자를 선택 (`throughput-ranked-op-selection`)

- 분류: `scheduling-batching`
- 병목: `gpu-idle`, `load-imbalance`
- 사용 저장소: 1개

## 사례

### [ray-project/ray](../../analyses/ray-project__ray.md)

- 근거: [python/ray/data/_internal/execution/streaming_executor_state.py · select_operator_to_run](https://github.com/ray-project/ray/blob/d5ddf42d2454b176738348b1df578e07b4a57979/python/ray/data/_internal/execution/streaming_executor_state.py)
- 학습에 쓰는 법: 여러 단계(수집·전처리·학습) 자원 배분을 고정 비율 대신 실시간 큐 상태로 결정

