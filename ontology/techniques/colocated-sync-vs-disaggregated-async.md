# Choose per-task placement: colocated sync for math/code RL, disaggregated async for agentic (SWE) RL (`colocated-sync-vs-disaggregated-async`)

- Category: `scheduling-batching`
- Bottleneck: `gpu-idle`, `tail-latency`
- Repositories: 1

Also known as: Choose a placement mode per task - colocated synchronous for math and code RL, separated asynchronous for agentic (SWE) RL

## Cases

### [ref/zhipu](../../analyses/ref__zhipu.md)

- Evidence: [https://arxiv.org/abs/2508.06471 · slime](https://arxiv.org/abs/2508.06471)
- Use in training: Make only tasks with long environment latency asynchronous.

