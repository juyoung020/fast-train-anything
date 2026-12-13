# Return only the first batch_size of num_envs to finish (async batching) (`async-partial-batch-recv`)

- Category: `env-vectorization`
- Bottleneck: `load-imbalance`, `straggler`, `tail-latency`
- Repositories: 1

Also known as: Collect and return only the first batch_size of num_envs to finish (asynchronous batching)

## Cases

### [sail-sg/envpool](../../analyses/sail-sg__envpool.md)

- Evidence: [envpool/core/async_envpool.h · AsyncEnvPool::Recv / is_sync_ (batch_ == num_envs_)](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/async_envpool.h), [envpool/core/state_buffer_queue.h · StateBufferQueue::Allocate (pos / batch_) % queue_size_](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/state_buffer_queue.h)
- Effect: claim: Atari 256 cores async 891,286 FPS vs sync 427,851 FPS; source: README.md; conditions: DGX-A100 256 cores, historical ALE benchmark
- Use in training: Set num_envs=2 x batch_size and overlap so the other half steps during policy inference, hiding CPU environment wait time
- Pitfalls: The returned env_id order differs each time, so it must be re-sorted into the buffer by env_id
- Pitfalls: The gain is large only in environments with big differences in episode length

```
is_sync_(batch_ == num_envs_ && ...)
std::size_t pos = alloc_count_.fetch_add(1);
std::size_t offset = (pos / batch_) % queue_size_;
return queue_[offset]->Allocate(num_players, order);
```

