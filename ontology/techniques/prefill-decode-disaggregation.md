# Separate prefill/decode clusters + distributed KV cache pool on idle GPU-server CPU, DRAM, SSD, prediction-based early rejection (`prefill-decode-disaggregation`)

- Category: `scheduling-batching`
- Bottleneck: `gpu-idle`, `kv-cache-memory`, `latency-bound`, `load-imbalance`, `memory-bandwidth`, `tail-latency`
- Repositories: 6

Also known as: For latency-sensitive serving, split prefill (compute-bound) and generation (memory-bound) onto different servers / Separate prefill and decode into different instances with different parallelism / Separate prefill and decode workers and transfer KV via NIXL / Separate prefill and generate slices, hand off KV cache through a transfer queue / Separate prefill/decode clusters + a distributed KV-cache pool on idle CPU, DRAM and SSD of GPU servers, with prediction-based early rejection / Split prefill and decode (and encoder) into different instances and hand off KV over RDMA

## Cases

### [AI-Hypercomputer/JetStream](../../analyses/AI-Hypercomputer__JetStream.md)

- Evidence: [jetstream/core/orchestrator.py · LLMOrchestrator (_prefill_backlog, _transfer_backlogs, _generate_backlogs, interleaved_mode)](https://github.com/AI-Hypercomputer/JetStream/blob/acd4f5ad50ed2fb38e0e5bd7defd81e34a62706c/jetstream/core/orchestrator.py)
- Use in training: In an RL rollout generator (long prompt + short generation), split prefill and decode devices to keep decode batches full

```
self._transfer_backlogs = [queue.Queue(1 if self._interleaved_mode else 4) ...]
# interleaved = same devices, disaggregated = separate slices
```

### [ai-dynamo/dynamo](../../analyses/ai-dynamo__dynamo.md)

- Evidence: [examples/router/custom-policy-example/disagg-filter-score-pick/src/picker.rs · disagg picker](https://github.com/ai-dynamo/dynamo/blob/b10c3e55026c7ca0e0246884ca2b64573fae161c/examples/router/custom-policy-example/disagg-filter-score-pick/src/picker.rs)
- Use in training: Separate so prefill does not block decode batches in long-prompt RL rollouts

### [deepseek-ai/open-infra-index](../../analyses/deepseek-ai__open-infra-index.md)

- Evidence: [202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md · prefill-decode disaggregation](https://github.com/deepseek-ai/open-infra-index/blob/56d86855fcf6e08fdfd45ce6280bd24322c93351/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)
- Use in training: Optimize TTFT and TBT separately in RL rollout generation servers too.

### [jax-ml/scaling-book](../../analyses/jax-ml__scaling-book.md)

- Evidence: [inference.md · for latency-sensitive, high-throughput serving, we typically have to separate prefill and generation](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/inference.md)
- Use in training: Rationale for separating resources between RLHF rollout generation and training phases

### [kvcache-ai/Mooncake](../../analyses/kvcache-ai__Mooncake.md)

- Evidence: [docs/source/design/architecture.md · Prefill/decode (PD) disaggregation, encoder-prefill-decode (EPD) disaggregation | Transfer Engine](https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/docs/source/design/architecture.md)
- Use in training: In RL, put rollouts (decode-heavy) and scoring/reference-model forwards (prefill-heavy) on different GPU pools
- Pitfalls: If KV transfer bandwidth is insufficient the disaggregation gain disappears — why multi-NIC aggregation is needed

### [ref/moonshot](../../analyses/ref__moonshot.md)

- Evidence: [https://arxiv.org/abs/2407.00079 · Mooncake](https://arxiv.org/abs/2407.00079)
- Effect: claim: 75% more requests handled on real load, up to 525% throughput in simulation; source: https://arxiv.org/abs/2407.00079; conditions: SLO met
- Use in training: KV reuse of shared prompt prefixes in RL rollouts.

