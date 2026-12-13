# Pathways: a single Python client gang-schedules thousands of accelerators via sharded async dataflow (futures) (`single-controller-async-dataflow`)

- Category: `multi-device`
- Bottleneck: `host-sync`, `launch-overhead`
- Repositories: 1

Also known as: Pathways: a single Python client gang-schedules thousands of accelerators with a sharded asynchronous dataflow (futures)

## Cases

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://arxiv.org/abs/2203.12533 · abstract](https://arxiv.org/abs/2203.12533)
- Effect: claim: ~100% accelerator utilization on 2048 TPUs SPMD; 16-stage pipeline comparable; source: https://arxiv.org/abs/2203.12533; conditions: MLSys 2022
- Use in training: Multi-pod and pipelines from one process

