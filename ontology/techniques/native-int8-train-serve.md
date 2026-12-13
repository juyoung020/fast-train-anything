# Train weights, activations and KV in int8 from scratch so training and serving precision match (`native-int8-train-serve`)

- Category: `quantization`
- Bottleneck: `correctness-risk`, `memory-bandwidth`
- Repositories: 1

Also known as: Train weights, activations and KV in int8 from the start so training and serving precision match

## Cases

### [ref/characterai](../../analyses/ref__characterai-optimizing-inference.md)

- Evidence: [https://dsdanielpark.github.io/llm/2024-06-25-CharacterAIOptimizing.html · int8](https://dsdanielpark.github.io/llm/2024-06-25-CharacterAIOptimizing.html)
- Use in training: Without post-quantization loss.

