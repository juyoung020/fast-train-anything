# ref/thinkingmachines

- URL: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- commit: `0`
- relevance: core

## Overview

Thinking Machines blog: batch invariance and truly on-policy RL, LoRA Without Regret.

## Techniques

### true-on-policy-bitwise-sampler — make the sampler and trainer bit-identical so the sample-vs-train log-probability KL is 0 (no importance correction needed)

- Category `verification`, Bottleneck correctness-risk, sample-efficiency
- Evidence: [https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ · True on-policy RL](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- Effect: without correction the reward collapses around step 318, with correction KL ~0.001, and with bit-identity KL is 0 (Qwen2.5-VL 8B, BigMath RLVR)
- Use in training: remove numerical mismatch as a cause of RL training instability.

