# Under context parallelism pad sequences to multiples of cp·2·tp and pair front/back chunks to balance causal attention work (`cp-causal-load-balance-pad`)

- Category: `parallelism-model`
- Bottleneck: `load-imbalance`
- Repositories: 1

Also known as: With context parallelism, pad sequences to multiples of cp·2·tp and pair front and back pieces to equalize causal-attention work

## Cases

### [NVIDIA-NeMo/RL](../../analyses/NVIDIA-NeMo__RL.md)

- Evidence: [docs/design-docs/sequence-packing-and-dynamic-batching.md · Understanding CP Load balancing](https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/design-docs/sequence-packing-and-dynamic-batching.md)
- Use in training: Removes the rank imbalance caused by the causal mask when splitting long sequences across GPUs
- Pitfalls: A naive front/back split makes later ranks compute most of the lower triangle of the causal mask

