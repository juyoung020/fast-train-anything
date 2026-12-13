# MQA (8x less KV than GQA) + alternating local/global attention + KV sharing across 2-3 neighboring layers cut KV cache 20x+ (`kv-cache-architecture-reduction`)

- Category: `kv-cache`
- Bottleneck: `kv-cache-memory`
- Repositories: 1

Also known as: MQA (KV 8x lower than GQA) + interleaved local/global attention + KV sharing across neighboring 2-3 layers -> KV cache 20x+ lower

## Cases

### [ref/characterai](../../analyses/ref__characterai-optimizing-inference.md)

- Evidence: [https://dsdanielpark.github.io/llm/2024-06-25-CharacterAIOptimizing.html · secondary summary](https://dsdanielpark.github.io/llm/2024-06-25-CharacterAIOptimizing.html)
- Use in training: Decide inference memory at the model design stage.
- Pitfalls: Figures are from a secondary summary - original not confirmed

