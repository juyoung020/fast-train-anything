# Shard-order shuffle + streaming shuffle drawing randomly from a fixed-size buffer (fill only initial at start, emit immediately) (`streaming-shuffle-buffer`)

- Category: `data-pipeline`
- Bottleneck: `dataloader-stall`, `memory-capacity`
- Repositories: 1

Also known as: Shard-order shuffle + a streaming shuffle that pops randomly from a fixed-size buffer (fills only initial at start and outputs immediately)

## Cases

### [webdataset/webdataset](../../analyses/webdataset__webdataset.md)

- Evidence: [src/webdataset/filters.py · _shuffle / detshuffle](https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/filters.py)
- Use in training: When shuffling replay and trajectory streams within a memory cap, trade randomness against memory with the buffer size
- Pitfalls: Without a seed it seeds with pid+time -> not reproducible, use detshuffle if reproducibility is needed
- Pitfalls: Less random right after start (initial is small)

```
for sample in data:
    buf.append(sample)
    if len(buf) < bufsize:
        buf.append(next(data))   # insert two at a time to fill the buffer faster
    if len(buf) >= initial:
        yield pick(buf, rng)
```

