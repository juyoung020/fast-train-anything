# ref/characterai

- URL: https://blog.character.ai/optimizing-ai-inference-at-character-ai/
- commit: `0`
- relevance: partial

## Overview

Character.AI's inference-optimization post (the original technical post's address moved, supplemented with secondary summaries): MQA, interleaving local/global attention, cross-layer KV sharing, a host KV cache across conversation turns at 95%, int8 native training.

## Speed claims

| Citation | Hardware | Scale | Value |
|---|---|---|---|
| serving costs have dropped by at least 33X since the 2022 launch | unknown | ~20,000 QPS | 33 x |

## Techniques

### kv-cache-architecture-reduction — MQA (KV 8x smaller than GQA) + interleaved local/global attention + KV sharing across 2-3 neighboring layers → KV cache reduced by over 20x

- Category `kv-cache`, Bottleneck kv-cache-memory
- Evidence: [https://dsdanielpark.github.io/llm/2024-06-25-CharacterAIOptimizing.html · secondary summary](https://dsdanielpark.github.io/llm/2024-06-25-CharacterAIOptimizing.html)
- Pitfalls: the numbers come from a secondary summary; the original was not checked
- Use in training: decide inference memory at the model-design stage.

### native-int8-train-serve — train weights, activations and KV in int8 from the start so training and serving precision match

- Category `quantization`, Bottleneck memory-bandwidth, correctness-risk
- Evidence: [https://dsdanielpark.github.io/llm/2024-06-25-CharacterAIOptimizing.html · int8](https://dsdanielpark.github.io/llm/2024-06-25-CharacterAIOptimizing.html)
- Use in training: without post-training quantization loss.

## Notes

- Cross-turn KV host-memory cache hit rate 95% (secondary summary).
