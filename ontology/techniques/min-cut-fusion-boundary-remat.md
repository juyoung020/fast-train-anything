# Choose tensors passed from producer to consumer fusion by min cut (igraph), recompute the rest on the consumer side; matmul, reduction and RNG outputs always saved (`min-cut-fusion-boundary-remat`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`, `memory-bandwidth`
- Repositories: 1

Also known as: Choose the tensor set passed from producer fusion to consumer fusion by min-cut (igraph), recompute the rest on the consumer side; matmul, reduction, and RNG outputs are always saved

## Cases

### [Lightning-AI/lightning-thunder](../../analyses/Lightning-AI__lightning-thunder.md)

- Evidence: [thunder/core/rematerialization.py · find_cut / rematerialize](https://github.com/Lightning-AI/lightning-thunder/blob/697b83fe17b1843f0136f25a266bf9ebe0b09640/thunder/core/rematerialization.py)
- Use in training: Choose saved activations between forward and backward by 'minimum bytes' and recompute cheap elementwise ops inside the backward fusion
- Pitfalls: If producer and consumer executors differ, outputs of ops the consumer cannot fuse are pinned to the producer

```
# We are going to use the igraph library to find the minimal cut between the
# producer and the consumer.
# This is needed to avoid rematerializing random or expensive primitives.
tags = {prims.OpTags.REDUCTION_OP, prims.OpTags.RANDOM_OP, prims.OpTags.MATMUL_OP}
required_producer_vars += tuple(chain.from_iterable(
    (y for y in x.flat_outs) for x in producer.subsymbols if has_tags(x, tags)))
```

