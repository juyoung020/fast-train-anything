# Context parallelism (CP): split the sequence axis across GPUs and exchange KV ring-attention style (`context-parallelism`)

- Category: `parallelism-model`
- Bottleneck: `activation-memory`, `memory-capacity`
- Repositories: 1

Also known as: Context parallelism (CP) that splits the sequence axis across GPUs and exchanges KV in ring-attention fashion

## Cases

### [pytorch/torchtitan](../../analyses/pytorch__torchtitan.md)

- Evidence: [torchtitan/distributed/context_parallel.py · context parallel setup](https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/distributed/context_parallel.py)
- Effect: claim: With CP 8 up to seq 262,144 (548 TPS/GPU, 84.5 GiB); source: docs/benchmarks/llama3_h100_202412_torchtitan.md; conditions: Llama 3.1 8B, 8xH100
- Use in training: When exceeding the memory limit with long sequences (e.g., long-episode transformer policies).
- Pitfalls: TPS/GPU drops sharply as the sequence grows - only when long context is needed.

