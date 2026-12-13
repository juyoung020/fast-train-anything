# Predict per-draft-token acceptance with a confidence head and verify only the prefix length that maximizes expected throughput on the measured curve (variable instead of fixed 5) (`confidence-scheduled-verification`)

- Category: `speculative-decoding`
- Bottleneck: `compute-bound`, `latency-bound`
- Repositories: 1

Also known as: Predict per-draft-token acceptance probability with a confidence head and verify only the prefix length maximizing expected throughput on the measured throughput curve (variable instead of fixed 5)

## Cases

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- Evidence: [doc/inference_deployment_qa.md · Speculative decoding](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md), [deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py · schedule_mtp_varlen](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py)
- Effect: claim: Verified tokens 5.00→3.2-4.4, acceptance length 3.29 vs 3.20, +5.4% at 60 concurrent per rank, +11.0% at 96; source: doc/inference_deployment_qa.md; conditions: EP64/DP64, Open-PerfectBlend
- Use in training: When accelerating rollout generation, spend verification compute only on tokens with high expected gain.
- Pitfalls: -1.5% at concurrency 16 — fixed is better when compute is spare.

