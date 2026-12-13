# Compute n×n pairwise collision forces with nested vmap, zeroing idx_b<=idx_a and non-colliding pairs via select (`pairwise-vmap-masked-forces`)

- Category: `contact-collision`
- Bottleneck: `algorithmic-complexity`, `branch-divergence`
- Repositories: 1

Also known as: Compute n x n pairwise collision forces with double vmap; zero idx_b<=idx_a and non-colliding pairs via select

## Cases

### [bold-lab-ai/JaxMARL](../../analyses/bold-lab-ai__JaxMARL.md)

- Evidence: [jaxmarl/environments/mpe/simple.py · SimpleMPE._apply_environment_force (__env_force_outer/__env_force_inner), _get_collision_force](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/simple.py)
- Use in training: For multi-agent envs with few entities (tens), O(n^2) all-pairs vmap + mask is the simplest and fastest GPU implementation
- Pitfalls: Half of the symmetric pairs are computed then discarded — for large n an upper-triangle index list halves compute (estimate)
- Pitfalls: select evaluates both branches, so a divide-by-zero NaN at dist=0 (same entity) can contaminate gradients

```
skip = idx_b <= idx_a
collision_force = self._get_collision_force(idx_a, idx_b, state)
xx = jax.lax.select(skip, l_a, collision_force)
penetration = jnp.logaddexp(0, -(dist - dist_min) / k) * k   # soft penetration
```

