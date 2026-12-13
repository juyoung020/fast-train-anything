# Deterministic global order based on canonical nodes: same sample order and resume when actual node/GPU counts change (`elastic-deterministic-shuffle`)

- Category: `data-pipeline`
- Bottleneck: `correctness-risk`, `dataloader-stall`
- Repositories: 1

Also known as: Deterministic global order based on canonical nodes - same sample order and resume even if the actual node and GPU counts change

## Cases

### [mosaicml/streaming](../../analyses/mosaicml__streaming.md)

- Evidence: [streaming/base/shuffle/py1e.py · get_shuffle_py1e](https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/shuffle/py1e.py), [streaming/base/partition/orig.py · get_partitions_orig](https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/partition/orig.py)
- Use in training: Even when interrupted and resumed on preemptible (spot) GPUs, continue the same data order to keep training-curve reproducibility
- Pitfalls: One of the canonical node count and the physical node count must divide the other
- Pitfalls: The docs recommend setting the canonical node count larger than the expected physical nodes (fewer shards crossing node boundaries)

```
run_rng = np.random.default_rng(seed)          # shard order fixed for the whole run
run_rng.shuffle(spans)
spans, super_spans = divide_spans(spans, num_samples, num_canonical_nodes)
epoch_rng = np.random.default_rng(seed + epoch)  # only the within-node order changes each epoch
```

