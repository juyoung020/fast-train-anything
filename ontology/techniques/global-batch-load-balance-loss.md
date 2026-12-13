# MoE load-balance loss from global-batch statistics instead of micro-batch (`global-batch-load-balance-loss`)

- Category: `optimizer-design`
- Bottleneck: `load-imbalance`
- Repositories: 1

Also known as: MoE load-balancing loss using global-batch statistics instead of micro-batch

## Cases

### [ref/alibaba](../../analyses/ref__alibaba.md)

- Evidence: [https://arxiv.org/abs/2505.09388 · global-batch load balancing](https://arxiv.org/abs/2505.09388)
- Use in training: Balance without preventing expert specialization.
- Pitfalls: Needs an all-reduce of the global statistics

