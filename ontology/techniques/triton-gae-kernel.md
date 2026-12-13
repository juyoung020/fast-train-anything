# One Triton program per (env, value) pair scans the horizon backward inside the kernel (`triton-gae-kernel`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `python-overhead`
- Repositories: 1

## Cases

### [Denys88/rl_games](../../analyses/Denys88__rl_games.md)

- Evidence: [rl_games/triton_kernels/gae_kernel.py · _gae_kernel, _triton_gae (grid = (num_envs * value_size,))](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/triton_kernels/gae_kernel.py), [benchmarks/bench_triton_gae.py · Benchmark](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/benchmarks/bench_triton_gae.py)
- Use in training: GAE goes from H kernel launches per step to 1 - removes pre-update latency in GPU-sim PPO
- Pitfalls: horizon is constexpr, so recompiles per horizon length
- Pitfalls: Estimate: each program handles only one scalar, so most CTA lanes idle and gains are small with few envs - room to improve by vectorizing several envs per block
- Pitfalls: Keeps a Python-loop fallback via RLG_NO_TRITON=1, checked with tests/test_triton_gae.py

```
for t_fwd in range(horizon):          # horizon: tl.constexpr
    t = horizon - 1 - t_fwd
    delta = reward_t + gamma * nextvalue * nextnonterminal - value_t
    lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
    tl.store(advs_ptr + adv_offset, lastgaelam)
```

