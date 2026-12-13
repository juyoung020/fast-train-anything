# Small models: on-policy distillation from a large model instead of RL (`on-policy-distillation-cheaper-than-rl`)

- Category: `algo-selection`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Small models use on-policy distillation from a large model instead of RL

## Cases

### [ref/alibaba](../../analyses/ref__alibaba.md)

- Evidence: [https://arxiv.org/abs/2505.09388 · Strong-to-Weak Distillation](https://arxiv.org/abs/2505.09388)
- Effect: claim: Qwen3-8B RL 17,920 GPU-hours vs distillation 1,800, with better performance; source: https://arxiv.org/abs/2505.09388; conditions: ''
- Use in training: Cuts the training cost of a model family to 1/10.

