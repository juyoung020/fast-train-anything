# Match delimiters in streaming output across chunk boundaries with incremental KMP, buffer incomplete UTF-8; no rescans (`incremental-kmp-stream-parse`)

- Category: `postprocessing-reduction`
- Bottleneck: `postprocessing-cost`
- Repositories: 1

Also known as: Match delimiters in streaming output across chunk boundaries with incremental KMP, buffering incomplete UTF-8; no rescanning of earlier text

## Cases

### [deepseek-ai/deepseek-recipe](../../analyses/deepseek-ai__deepseek-recipe.md)

- Evidence: [https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md · How is streaming output parsed?](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md)
- Use in training: Parse rollout outputs (before reward computation) incrementally.

