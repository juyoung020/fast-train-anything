# Without an SWA KV cache, recompute only the last 128 tokens and clip the window into the replay span: approximate SWA cache with recompute cost constant in context length (`swa-bounded-replay`)

- Category: `kv-cache`
- Bottleneck: `compute-bound`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Without an SWA KV cache, recompute only the last 128 tokens and clip the window into the replay span as an approximate SWA cache — recompute cost becomes a constant independent of context length

## Cases

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- Evidence: [doc/inference_deployment_qa.md · KV cache hits and recomputation](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md), [deepinfer/model_executor/input_metadata/yoco.py · yoco](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/deepinfer/model_executor/input_metadata/yoco.py)
- Effect: claim: Decoder SWA replay nearly halves total prefill compute; source: doc/inference_deployment_qa.md; conditions: V4.1, 140 tokens retained
- Use in training: If cache reconstruction needs long recomputation, approximately replay only a short tail.
- Pitfalls: Approximate, so accuracy validation needed (example yoco_equiv.py).

