# Preallocate pipeline output memory as (batches_ahead+2) slots, rotating a CUDA stream and event per slot (`preallocated-batch-slots`)

- Category: `memory-layout`
- Bottleneck: `dataloader-stall`, `host-sync`
- Repositories: 1

Also known as: Preallocate pipeline output memory as (batches_ahead+2) slots and rotate a CUDA stream/event per slot

## Cases

### [libffcv/ffcv](../../analyses/libffcv__ffcv.md)

- Evidence: [ffcv/loader/epoch_iterator.py · EpochIterator.__init__ (allocate_memory, cuda_streams)](https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/loader/epoch_iterator.py)
- Use in training: Preallocate rollout/batch buffers as ring slots and overlap H2D with a stream per slot

```
self.cuda_streams = [(ch.cuda.Stream() if IS_CUDA else None)
                     for _ in range(self.loader.batches_ahead + 2)]
self.memory_allocations = self.loader.graph.allocate_memory(
    self.loader.batch_size, self.loader.batches_ahead + 2)
```

