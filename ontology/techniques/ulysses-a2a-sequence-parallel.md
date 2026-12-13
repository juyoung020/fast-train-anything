# Ulysses sequence parallel: all-to-all on q/k/v switches sequence sharding to head sharding, then local attention (`ulysses-a2a-sequence-parallel`)

- Category: `parallelism-model`
- Bottleneck: `activation-memory`, `communication`
- Repositories: 2

Also known as: Ulysses - split the sequence axis and switch to the head axis for compute via all-to-all before and after attention / Ulysses sequence parallelism - switch q/k/v from 'sequence split' to 'head split' with all-to-all and then do local attention, with backward using the same all-to-all with the scatter/gather axes swapped

## Cases

### [modelscope/ms-swift](../../analyses/modelscope__ms-swift.md)

- Evidence: [swift/sequence_parallel/ulysses.py · _SeqAllToAll / DistributedAttention.forward](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/sequence_parallel/ulysses.py)
- Use in training: In long-context SFT and RL, divide activation memory by the GPU count and bundle communication into 4 all-to-alls per layer
- Pitfalls: The head count must be divisible by the SP size (otherwise NotImplementedError) - with few GQA KV heads the Ulysses size cap is low
- Pitfalls: Ulysses first, with the remaining multiple handled by ring attention (two-stage hybrid) to get past the head-count limit

```
query_layer = _SeqAllToAll.apply(self.sequence_parallel.sp_group, query, self.scatter_idx, self.gather_idx)
...
def backward(ctx, *grad_output):
    return None, _SeqAllToAll.apply(ctx.group, *grad_output, ctx.gather_idx, ctx.scatter_idx), None, None
```

### [ref/microsoft](../../analyses/ref__microsoft-zeropp-ulysses-domino.md)

- Evidence: [https://arxiv.org/abs/2309.14509 · DeepSpeed-Ulysses](https://arxiv.org/abs/2309.14509)
- Effect: claim: 4x longer sequences 2.5x faster than before; communication volume constant when sequence and devices grow proportionally; source: https://arxiv.org/abs/2309.14509; conditions: ''
- Use in training: Long-context training.
- Pitfalls: Parallelism <= number of heads

