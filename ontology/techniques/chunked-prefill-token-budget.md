# Prefill long prompts in chunks (Pallas chunked_prefill_attention) (`chunked-prefill-token-budget`)

- Category: `scheduling-batching`
- Bottleneck: `load-imbalance`, `memory-capacity`, `tail-latency`
- Repositories: 3

Also known as: Chunked-prefill request queue / Set a token budget each step and cut long prefills to mix them into one batch with decode

## Cases

### [AI-Hypercomputer/JetStream](../../analyses/AI-Hypercomputer__JetStream.md)

- Evidence: [experimental/jax/inference/kernel/attention/tpu/chunked_prefill_attention.py · chunked prefill kernel](https://github.com/AI-Hypercomputer/JetStream/blob/acd4f5ad50ed2fb38e0e5bd7defd81e34a62706c/experimental/jax/inference/kernel/attention/tpu/chunked_prefill_attention.py), [jetstream/engine/chunked_prefill.py · chunked_prefill](https://github.com/AI-Hypercomputer/JetStream/blob/acd4f5ad50ed2fb38e0e5bd7defd81e34a62706c/jetstream/engine/chunked_prefill.py)
- Use in training: Reduce prefill peak memory in long-context rollouts

### [ModelTC/LightLLM](../../analyses/ModelTC__LightLLM.md)

- Evidence: [lightllm/server/router/req_queue/chunked_prefill/impl.py · ChunkedPrefillQueue](https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/router/req_queue/chunked_prefill/impl.py)
- Use in training: Keep long prompts from blocking decode
- Pitfalls: DP mode lengthens the scheduling interval to gather more requests for balance (code comment)

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- Evidence: [vllm/v1/core/sched/scheduler.py · Scheduler.schedule (token_budget, long_prefill_token_threshold)](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/core/sched/scheduler.py)
- Use in training: Fix tokens per step so other samples' decode does not stall even when a long-context prompt arrives
- Pitfalls: If the budget is too small the prefill is split over several steps and time to first token grows

```
token_budget = self.max_num_scheduled_tokens
...
if 0 < long_prefill_token_threshold < num_new_tokens:
    num_new_tokens = long_prefill_token_threshold
```

