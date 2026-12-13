# Pad sequence length to multiples of 128 to bound kernel/cache shape count (`pad-to-multiple-bound-shapes`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`, `recompilation`
- Repositories: 1

Also known as: Pad sequence length to multiples of 128 to limit kernel/cache shape count

## Cases

### [huggingface/trl](../../analyses/huggingface__trl.md)

- Evidence: [docs/source/reducing_memory_usage.md · Padding sequences to a multiple / cuDNN attention on H100 and B200 GPUs](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md)
- Use in training: Prevents shape explosion (compile, cuDNN plan cache) with variable-length inputs
- Pitfalls: H100·B200 cuDNN SDPA permanently keeps several MB of host memory per new length (pytorch#202607) → lengths must be bucketed

