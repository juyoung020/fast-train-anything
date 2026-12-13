# Atomic-pointer ring buffer + lightweight semaphore action queue, state buffer with atomic slot offsets (`lockfree-action-state-queues`)

- Category: `cpu-parallel`
- Bottleneck: `host-sync`, `python-overhead`
- Repositories: 1

Also known as: Atomic-pointer ring buffer + lightweight-semaphore action queue, slot-atomic-offset state buffer

## Cases

### [sail-sg/envpool](../../analyses/sail-sg__envpool.md)

- Evidence: [envpool/core/action_buffer_queue.h · ActionBufferQueue::EnqueueBulk / Dequeue](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/action_buffer_queue.h), [envpool/core/state_buffer.h · StateBuffer::Allocate (offsets_.fetch_add(num_players<<32|1))](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/state_buffer.h)
- Use in training: The core structure of a CPU environment server where worker threads take actions and write results without the Python GIL or inter-process serialization
- Pitfalls: Queue size fixed at num_envs*2, and putting an action into one env twice is blocked by a pending_ check
- Pitfalls: Player offset and shared offset are packed in one 64-bit value and updated with a single fetch_add (upper 32 bits = player)

```
uint64_t pos = alloc_ptr_.fetch_add(action.size());
for (i...) queue_[(pos + i) % queue_size_] = action[i];
sem_.signal(action.size());
uint64_t increment = static_cast<uint64_t>(num_players) << 32 | 1;
uint64_t offsets = offsets_.fetch_add(increment);
```

