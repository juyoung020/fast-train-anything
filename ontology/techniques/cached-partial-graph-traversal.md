# nnx.cached_partial 로 모델·옵티마이저 그래프 순회를 캐시, 매 스텝 상태 평탄화만 (`cached-partial-graph-traversal`)

- 분류: `jit-compilation`
- 병목: `python-overhead`
- 사용 저장소: 1개

## 사례

### [google/flax](../../analyses/google__flax.md)

- 근거: [docs_nnx/guides/performance.md · nnx.cached_partial](https://github.com/google/flax/blob/485e81854669c5464699cec8fb982a67977d5e75/docs_nnx/guides/performance.md), [flax/nnx/graph.py · graph traversal](https://github.com/google/flax/blob/485e81854669c5464699cec8fb982a67977d5e75/flax/nnx/graph.py)
- 학습에 쓰는 법: 작은 모델·빠른 스텝 RL 학습에서 프레임워크 오버헤드 제거
- 함정: 캐시된 그래프 구조는 스텝 중 바뀌면 안 됨(Variable 값 갱신만)

```
cached_train_step = nnx.cached_partial(train_step, model, optimizer, metrics)
```

