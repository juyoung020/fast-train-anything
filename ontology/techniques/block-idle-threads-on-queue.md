# 할 일 없는 스레드는 큐 get 에서 블로킹해 GIL 을 돌려줌(폴링 금지), generate 스레드만 논블로킹 (`block-idle-threads-on-queue`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [AI-Hypercomputer/JetStream](../../analyses/AI-Hypercomputer__JetStream.md)

- 근거: [jetstream/core/orchestrator.py · module docstring (GIL contention), _detokenize_thread](https://github.com/AI-Hypercomputer/JetStream/blob/acd4f5ad50ed2fb38e0e5bd7defd81e34a62706c/jetstream/core/orchestrator.py)
- 학습에 쓰는 법: 파이썬 액터·로거 스레드가 학습 루프 스레드의 GIL 을 뺏지 않게 블로킹 큐로 짠다

```
# continual queue get operations chop control and mean that we do not achieve good throughput
```

