# Idle threads block on queue get to release the GIL (no polling); only the generate thread is non-blocking (`block-idle-threads-on-queue`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `python-overhead`
- Repositories: 1

## Cases

### [AI-Hypercomputer/JetStream](../../analyses/AI-Hypercomputer__JetStream.md)

- Evidence: [jetstream/core/orchestrator.py · module docstring (GIL contention), _detokenize_thread](https://github.com/AI-Hypercomputer/JetStream/blob/acd4f5ad50ed2fb38e0e5bd7defd81e34a62706c/jetstream/core/orchestrator.py)
- Use in training: Write Python actor/logger threads with blocking queues so they do not steal the GIL from the training-loop thread

```
# continual queue get operations chop control and mean that we do not achieve good throughput
```

