# Attention and shared experts in DP, routed experts in cross-node EP (prefill EP32, decode EP144) for larger per-expert batches (`attention-dp-moe-ep`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `memory-bandwidth`
- Repositories: 1

Also known as: DP for attention and shared experts, cross-node EP for routed experts (prefill EP32, decode EP144) to increase per-expert batch size

## Cases

### [deepseek-ai/open-infra-index](../../analyses/deepseek-ai__open-infra-index.md)

- Evidence: [202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md · Large-scale Cross-node Expert Parallelism](https://github.com/deepseek-ai/open-infra-index/blob/56d86855fcf6e08fdfd45ce6280bd24322c93351/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)
- Use in training: Sparse MoE needs wider EP to grow per-expert batch for GEMM efficiency.
- Pitfalls: Load balancing across DP instances is required (3 balancers for prefill, decode, EP).

