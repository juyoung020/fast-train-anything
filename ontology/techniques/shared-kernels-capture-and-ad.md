# Same Warp kernels shared by the CUDA Graph path and reverse-mode AD (BPTT) path, buffers passed as arguments (`shared-kernels-capture-and-ad`)

- Category: `differentiation`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: Same Warp kernels shared by the CUDA Graph path and reverse-mode AD (BPTT) path; buffers passed as arguments

## Cases

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- Evidence: [docs/design/execution.md · ### Capture and automatic differentiation share one prerequisite](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/design/execution.md)
- Use in training: To do gain tuning and policy learning with a differentiable sim and fast rollouts with the same kernels, one host-boundary removal effort enables both
- Pitfalls: Memory models differ (capture = persistent double buffer, BPTT = one state per step) → components must take buffers as arguments, not own them

