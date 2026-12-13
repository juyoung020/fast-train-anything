# Replace the serial send-recv chain of linear-attention sequence parallelism with local KV state computation + AllGather (`lasp-plus-allgather-kv-state`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `load-imbalance`
- Repositories: 1

Also known as: Replace the serial send-recv chain of linear-attention sequence parallelism with local KV-state computation + AllGather, removing padding with varlen ring attention

## Cases

### [ref/minimax](../../analyses/ref__minimax.md)

- Evidence: [https://arxiv.org/abs/2501.08313 · LASP+ / Varlen Ring Attention](https://arxiv.org/abs/2501.08313)
- Use in training: 1M-context training.
- Pitfalls: varlen LASP+ pads input to 256 blocks

