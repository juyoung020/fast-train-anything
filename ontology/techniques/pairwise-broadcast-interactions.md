# Multi-agent pairwise checks (distance, angle, hit) in one [n,n] broadcast (`pairwise-broadcast-interactions`)

- Category: `vectorization`
- Bottleneck: `algorithmic-complexity`, `python-overhead`
- Repositories: 1

Also known as: Multi-agent mutual checks (distance, angle, hit) in a single [n,n] broadcast

## Cases

### [jjshoots/PyFlyt](../../analyses/jjshoots__PyFlyt.md)

- Evidence: [PyFlyt/pz_envs/fixedwing_envs/ma_fixedwing_dogfight_env.py · MAFixedwingDogfightEnv._compute_combat_state](https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/pz_envs/fixedwing_envs/ma_fixedwing_dogfight_env.py)
- Use in training: For dogfight/swarm rewards, compute aim cone, range and pursuit checks with [n,n] tensors instead of agent-pair loops
- Pitfalls: NaN on the diagonal (distance 0 to self); code comment warns of downstream propagation

```
separation = self.attitudes[None, :, -1, :] - self.attitudes[:, None, -1, :]
current_distances = np.linalg.norm(separation, axis=-1)
current_angles = np.arccos(np.sum(separation * forward_vecs[:, None, :], axis=-1) / current_distances)
current_hits = in_cone & in_range & chasing
```

