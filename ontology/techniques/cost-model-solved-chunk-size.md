# Instead of a fixed prefill chunk size, solve a fitted quadratic cost model cost(q,c) against the step-time budget for max q (<=32,768) (`cost-model-solved-chunk-size`)

- Category: `scheduling-batching`
- Bottleneck: `load-imbalance`, `tail-latency`
- Repositories: 1

Also known as: Instead of a fixed prefill chunk size, solve a fitted quadratic cost model cost(q,c) against the step-time budget for the max q (<=32,768); budget is all-reduce MIN across the DP group

## Cases

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- Evidence: [doc/inference_deployment_qa.md · Prefill Load Balancer](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md), [csrc/engine/flops_estimator.hpp · flops_estimator](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/csrc/engine/flops_estimator.hpp)
- Effect: claim: ~80% of a perfectly balanced offline bench across full load balancing; source: doc/inference_deployment_qa.md; conditions: production
- Use in training: Fill variable-length batches by predicted time rather than token count (accounting for attention's quadratic term).

