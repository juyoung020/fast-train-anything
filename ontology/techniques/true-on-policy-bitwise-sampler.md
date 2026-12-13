# Make sampler and trainer bitwise identical so sampler-trainer log-prob KL is 0 (no importance correction needed) (`true-on-policy-bitwise-sampler`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `sample-efficiency`
- Repositories: 1

Also known as: Make the sampler and trainer bit-identical so the sample-vs-train log-probability KL is 0 (no importance correction needed)

## Cases

### [ref/thinkingmachines](../../analyses/ref__thinkingmachines-nondeterminism-lora.md)

- Evidence: [https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ · True on-policy RL](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- Effect: claim: Without correction reward collapses around step 318, with correction KL ~0.001, bit-identical gives KL 0; source: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/; conditions: Qwen2.5-VL 8B, BigMath RLVR
- Use in training: Remove numerical mismatch from the causes of RL training instability.

