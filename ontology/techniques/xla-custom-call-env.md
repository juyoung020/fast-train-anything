# Get env.step as a jax function via envpool's xla() handle and jit the whole rollout (`xla-custom-call-env`)

- Category: `jit-compilation`
- Bottleneck: `host-sync`, `python-overhead`
- Repositories: 2

Also known as: Receive env.step as a jax function through envpool's xla() handle and jit the whole rollout / Register environment send/recv as XLA custom calls and call them inside jax.jit loops

## Cases

### [sail-sg/envpool](../../analyses/sail-sg__envpool.md)

- Evidence: [envpool/core/xla.h · XlaSend / XlaRecv, GpuBufferToArray (CopyDeviceToHostAsync)](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/xla.h)
- Use in training: Even a CPU simulator can go inside a jax.lax.fori_loop/scan rollout, removing Python-loop and dispatch overhead
- Pitfalls: XLA interface is disabled if there is a container type or dynamic-dimension spec (HasContainerType, HasDynamicDim)
- Pitfalls: The environment itself is on the CPU, so with a GPU policy a D2H/H2D copy remains every step

```
envpool::cuda_driver::Api().CopyDeviceToHostAsync(
    ret.Data(), buffer, ret.size * ret.element_size, stream);
```

### [vwxyzjn/cleanrl](../../analyses/vwxyzjn__cleanrl.md)

- Evidence: [cleanrl/ppo_atari_envpool_xla_jax_scan.py · envs.xla() return values step_env, step_env_wrappeed](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_envpool_xla_jax_scan.py)
- Use in training: Keep policy, storage and GAE inside one jit boundary even when using a CPU sim
- Pitfalls: Episode statistics must also be carried as jax state (episode_stats) so no Python outside the loop is needed

```
handle, recv, send, step_env = envs.xla()
def step_env_wrappeed(episode_stats, handle, action):
    handle, (next_obs, reward, next_done, info) = step_env(handle, action)
```

