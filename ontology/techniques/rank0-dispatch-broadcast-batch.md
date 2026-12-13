# DataLoaderDispatcher: only rank0 reads the dataset, concatenates num_processes batches, broadcasts the structure with broadcast_object_list… (`rank0-dispatch-broadcast-batch`)

- Category: `data-pipeline`
- Bottleneck: `dataloader-stall`, `preprocessing-cost`
- Repositories: 1

Also known as: DataLoaderDispatcher; only rank0 reads the dataset, concatenates num_processes batches, announces structure via broadcast_object_list, then broadcasts and splits tensors

## Cases

### [huggingface/accelerate](../../analyses/huggingface__accelerate.md)

- Evidence: [src/accelerate/data_loader.py · DataLoaderDispatcher._fetch_batches / __iter__](https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/data_loader.py)
- Use in training: Avoid duplicate reads for unshardable streaming datasets
- Pitfalls: rank0 becomes a preprocessing bottleneck and every batch incurs a pickle broadcast (host sync); only when sharding is impossible, like iterable/streaming datasets
- Pitfalls: TP sends replicated copies of the same batch

```
if self.state.process_index == 0:
    ...
    for _ in range(self.state.num_processes):
        batches.append(next(iterator))
...
broadcast_object_list(batch_info)
```

