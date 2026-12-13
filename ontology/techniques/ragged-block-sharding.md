# RaggedShard: asymmetric element/row/block sharding with per-device ratios (local_units) and prefix dims over contiguous memory (`ragged-block-sharding`)

- Category: `parallelism-data`
- Bottleneck: `communication`, `load-imbalance`
- Repositories: 1

Also known as: RaggedShard - specify per-device ratios (local_units) and a prefix dimension (dims) on contiguous memory for element-, row- and block-wise asymmetric sharding, with redistribute, elementwise operations and reductions (AdamW, clip_grad_norm_) supported as is

## Cases

### [volcengine/veScale](../../analyses/volcengine__veScale.md)

- Evidence: [docs/texts/raggedshard.md · RaggedShard(Placement)](https://github.com/volcengine/veScale/blob/d9a2957b94647b0cf1e840fe32ee274d4eb930fc/docs/texts/raggedshard.md), [vescale/dtensor/_redistribute.py · redistribute](https://github.com/volcengine/veScale/blob/d9a2957b94647b0cf1e840fe32ee274d4eb930fc/vescale/dtensor/_redistribute.py)
- Use in training: When using block-wise quantization (FP8 block scales) or matrix-wise optimizers (Muon) with FSDP, align shard boundaries to blocks.
- Pitfalls: More complex communication pattern than symmetric Shard - for optimizers where block boundaries matter, such as block quantization and Muon.

```
class RaggedShard(Placement):
    dims: tuple[int, ...]
    local_units: tuple[int, ...]   # e.g. (1, 2, 1, 1) -> 20%/40%/20%/20%
```

