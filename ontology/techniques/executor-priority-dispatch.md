# trace 의 각 연산을 실행기 목록 우선순위대로 청구(전용 커널 실행기 먼저, 남은 것은 융합 실행기, 마지막은 항상 실행기) (`executor-priority-dispatch`)

- 분류: `codegen`
- 병목: `developer-time`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [Lightning-AI/lightning-thunder](../../analyses/Lightning-AI__lightning-thunder.md)

- 근거: [thunder/executors/passes.py · _transform_for_operator_executor_execution / transform_for_execution](https://github.com/Lightning-AI/lightning-thunder/blob/697b83fe17b1843f0136f25a266bf9ebe0b09640/thunder/executors/passes.py)
- 학습에 쓰는 법: attention·LayerNorm 은 전용 커널, 나머지 원소별 연산은 융합 컴파일러에 맡기는 혼합 구성
- 함정: 전용 실행기가 연산을 가져가면 그 경계에서 융합이 끊김 — 우선순위를 측정으로 정해야 함

```
# Transforms a trace by determining which execution transforms to call given the list of executors in priority order
#   - for fusion executors, check if the symbol can be fused (done later)
# Step 3 "Always" executors are given the opportunity to execute unclaimed symbols
```

