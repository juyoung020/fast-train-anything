# Workers write directly into their slot of the final batch array (no gather copy) (`write-into-batch-slot`)

- Category: `memory-layout`
- Bottleneck: `memory-roundtrip`, `serialization`
- Repositories: 1

Also known as: Workers write directly into their own slot of the final batch array (no gather copy)

## Cases

### [sail-sg/envpool](../../analyses/sail-sg__envpool.md)

- Evidence: [envpool/core/state_buffer.h · StateBuffer::Allocate -> WritableSlice{arr, done_write}](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/state_buffer.h), [envpool/core/state_buffer_queue.h · StateBufferQueue::Wait (stock_buffer_ swap)](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/state_buffer_queue.h)
- Use in training: When handing observation batches to numpy, do not stack per-env arrays - write into rows of a [B, ...] buffer from the start
- Pitfalls: Background threads (processor_count/64 of them) prepare the next batch's buffer in advance - removing allocation latency from the hot path

```
state.emplace_back(a[shared_offset]);   // one row of the batch array as a view
return WritableSlice{.arr = std::move(state), .done_write = [this]() { Done(); }};
std::swap(queue_[offset], newbuf);      // hand over the completed buffer and swap in a new one
```

