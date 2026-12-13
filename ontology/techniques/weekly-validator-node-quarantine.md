# Weekly automatic validators (memory test, GEMM stress, intra-node allreduce bandwidth) remove bad nodes from scheduling + 5-minute checkpoints (`weekly-validator-node-quarantine`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `straggler`
- Repositories: 1

Also known as: A weekly automated validator (memory test, GEMM stress, intra-node allreduce bandwidth) excludes bad nodes from the schedule + checkpoints every 5 minutes

## Cases

### [ref/deepseek](../../analyses/ref__deepseek.md)

- Evidence: [https://arxiv.org/abs/2408.14158 · Reliability strategies](https://arxiv.org/abs/2408.14158)
- Effect: claim: Xid 74 (NVLink) is 42.57% of Xid errors; source: https://arxiv.org/abs/2408.14158; conditions: 1 year of operation
- Use in training: Block slow or failed devices from taking down everything via pre-checks.

