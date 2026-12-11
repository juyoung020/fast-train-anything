# 함수 호출을 기록해 출력에서 역추적, 래퍼·미사용 연산을 뺀 DAG 로 재실행 (`trace-prune-wrapper-ops`)

- 분류: `jit-compilation`
- 병목: `python-overhead`
- 사용 저장소: 1개

## 사례

### [djl11/ivy](../../analyses/djl11__ivy.md)

- 근거: [ivy/tracer/wrapping.py · _wrap_function_for_op_logging](https://github.com/djl11/ivy/blob/82b4d67c8d8af9af7ace1d7a02bac9770b50628e/ivy/tracer/wrapping.py), [ivy/tracer/graph.py · Graph.connect](https://github.com/djl11/ivy/blob/82b4d67c8d8af9af7ace1d7a02bac9770b50628e/ivy/tracer/graph.py), [ivy/tracer/source_gen.py · module](https://github.com/djl11/ivy/blob/82b4d67c8d8af9af7ace1d7a02bac9770b50628e/ivy/tracer/source_gen.py)
- 학습에 쓰는 법: 다층 래퍼(추상화 레이어)가 있는 환경·정책 코드를 한 번 트레이스해 원시 연산만 남긴 함수로 바꿔 파이썬 오버헤드를 없앤다.
- 함정: 파이썬 제어 흐름·동적 형상을 완전히 잡지 못함(README Cons)
- 함정: id(메모리 주소)로 입출력 연결 — 텐서 재사용·인플레이스에 취약(추정)

```
torch.nn.functional.linear = _wrap_function_for_op_logging(torch.nn.functional.linear, graph)
```

