# optimize_memory_usage: reuse obs[(i+1)%N] instead of storing next_obs separately (`next-obs-dedup-replay`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`
- Repositories: 1

Also known as: optimize_memory_usage - do not store next_obs separately; reuse obs[(i+1)%N]

## Cases

### [DLR-RM/stable-baselines3](../../analyses/DLR-RM__stable-baselines3.md)

- Evidence: [stable_baselines3/common/buffers.py · ReplayBuffer.add / ReplayBuffer._get_samples](https://github.com/DLR-RM/stable-baselines3/blob/928637704bac7a3334a82c5f01b5f022d514384c/stable_baselines3/common/buffers.py)
- Use in training: Nearly halves replay memory for image observations.
- Pitfalls: Forbidden together with handle_timeout_termination due to a bug (constructor check)
- Pitfalls: Warns after checking available memory with psutil

```
if self.optimize_memory_usage:
    next_obs = self._normalize_obs(self.observations[(batch_inds + 1) % self.buffer_size, env_indices, :], env)
```

