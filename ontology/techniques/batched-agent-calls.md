# Gather parallel env observations and call agent act/observe once (timestep-synchronous) (`batched-agent-calls`)

- Category: `env-vectorization`
- Bottleneck: `launch-overhead`, `python-overhead`
- Repositories: 1

Also known as: Gather parallel-environment observations and call the agent's act/observe once (timestep-synchronous)

## Cases

### [tensorforce/tensorforce](../../analyses/tensorforce__tensorforce.md)

- Evidence: [tensorforce/execution/runner.py · Runner.run(batch_agent_calls, sync_timesteps), handle_observe_joint, handle_act_joint](https://github.com/tensorforce/tensorforce/blob/b05defa283d8054d3165740c74c6604aa38c81d4/tensorforce/execution/runner.py)
- Use in training: Bundle policy inference of N environments into one batch to cut GPU call count to 1/N.
- Pitfalls: Batched calls force timestep synchronization - waits for the slowest environment

```
self.batch_agent_calls = batch_agent_calls or (self.num_vectorized is not None)
self.sync_timesteps = sync_timesteps or self.batch_agent_calls
```

