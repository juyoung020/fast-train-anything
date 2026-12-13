# Balance tensor write items across writer threads and files by greedy descending size (LPT) (`size-balanced-write-buckets`)

- Category: `data-pipeline`
- Bottleneck: `load-imbalance`, `straggler`
- Repositories: 1

Also known as: Balance tensor write items across writer threads/files with greedy largest-first (LPT) by size

## Cases

### [ByteDance-Seed/ByteCheckpoint](../../analyses/ByteDance-Seed__ByteCheckpoint.md)

- Evidence: [bytecheckpoint/engine/store_engine.py · _split_by_size_and_type](https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/engine/store_engine.py)
- Use in training: In parallel writes the slowest thread determines total save time, so balance by size.
- Pitfalls: Byte (BYTE_IO) items are round-robin - imbalanced if large pickle objects exist

```
tensor_w.sort(key=_item_size, reverse=True)
for wi in tensor_w:
    idx = min(enumerate(bucket_sizes), key=lambda x: x[1])[0]
    buckets[idx].append(wi); bucket_sizes[idx] += _item_size(wi)
```

