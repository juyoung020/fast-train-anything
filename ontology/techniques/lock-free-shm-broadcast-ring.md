# Broadcast schedule results across ranks via a /dev/shm power-of-two ring buffer + per-rank lock-free atomic cursors (release/acquire) (`lock-free-shm-broadcast-ring`)

- Category: `thread-sync-reduction`
- Bottleneck: `host-sync`, `lock-contention`, `serialization`
- Repositories: 1

Also known as: Broadcast cross-rank schedule results via a /dev/shm power-of-two ring buffer + per-rank lock-free atomic cursors (release/acquire); waiting via pause/yield spin

## Cases

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- Evidence: [csrc/shm_broadcast.cpp · ShmBroadcast](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/csrc/shm_broadcast.cpp)
- Use in training: In multi-process training/rollouts, pass per-step metadata via a shared-memory ring instead of pipes/queues.
- Pitfalls: When the ring is full, waits for the slowest reader.

```
static_assert(std::atomic<size_t>::is_always_lock_free, ...);
store_head(0, written, std::memory_order_release);
const size_t written = load_head(0, std::memory_order_acquire);
```

