# Push run history entries into an unbounded queue; one consumer thread handles plugin and file writes (`single-consumer-history-queue`)

- Category: `postprocessing-reduction`
- Bottleneck: `lock-contention`, `postprocessing-cost`, `tail-latency`
- Repositories: 1

Also known as: Push execution history items into an unbounded queue; a single consumer thread handles plugin and file writes

## Cases

### [DLR-RM/RAFCON](../../analyses/DLR-RM__RAFCON.md)

- Evidence: [source/rafcon/core/execution/consumer_manager.py · ExecutionHistoryConsumerManager](https://github.com/DLR-RM/RAFCON/blob/9c51f9676e59478f8d105114d60a11dbe1fabaf5/source/rafcon/core/execution/consumer_manager.py)
- Use in training: Move training-loop logging/checkpoint writes to a queue and separate thread to avoid step latency.
- Pitfalls: Unbounded queue grows memory if consumption is slow

```
# Only have one thread here that will call the notify function of each consumer
# The advantage it that the consumer authors don't have to care about threading
```

