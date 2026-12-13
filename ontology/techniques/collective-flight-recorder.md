# NCCL flight recorder (collective ring-buffer log) + online config-change tracking + slow-rank detection to find hang causes fast (`collective-flight-recorder`)

- Category: `diagnose`
- Bottleneck: `gpu-idle`, `straggler`
- Repositories: 1

Also known as: NCCL flight recorder (collective-communication ring-buffer log) + online config-change tracking + slow-rank detection to find hang causes quickly

## Cases

### [ref/meta](../../analyses/ref__meta-llama3-llama4-pytorch-blogs.md)

- Evidence: [https://arxiv.org/abs/2407.21783 · 3.3.4 Reliability](https://arxiv.org/abs/2407.21783)
- Effect: claim: Over 54 days with 419 unplanned interruptions (78% hardware, GPU 30.1%, HBM3 17.2%), effective training time over 90% with 3 manual interventions; source: https://arxiv.org/abs/2407.21783; conditions: 16K H100
- Use in training: Point to hangs and slowdowns of large jobs by rank.
- Pitfalls: Midday temperature causes 1-2% daily throughput variation, with synchronous power swings of tens of MW

